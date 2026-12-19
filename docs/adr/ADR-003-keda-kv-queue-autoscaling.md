# ADR-003: KEDA Autoscaling on vLLM KV-Cache and Waiting Queue vs. CPU HPA

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

Autoscaling GPU-backed LLM inference replicas on Kubernetes presents two operational realities that break standard web-service autoscaling assumptions:

1. **Inference bottlenecks live on the GPU, not host CPU or system RAM.** A vLLM replica serving `Qwen/Qwen2.5-7B-Instruct-AWQ` on a 24 GB NVIDIA L4 GPU spends its compute inside CUDA kernels and its memory inside 24 GB GDDR6 VRAM (300 GB/s memory bandwidth, hosting PagedAttention KV-cache blocks; or HBM on datacenter A100/H100 GPUs). Even when the GPU's KV cache is 98% full and dozens of prompts are blocked in `vllm:num_requests_waiting`, host CPU utilization often sits at only 10–30% (handling lightweight Python `asyncio` scheduling and tokenization) and host RAM stays flat once model weights have moved to VRAM.
2. **Cold starts are slow and warm KV caches are valuable.** Bringing a new GPU vLLM pod online takes 30–90+ seconds (container startup, CUDA driver initialization, loading ~5.5 GB AWQ model weights from the per-node `hostPath` model cache, CUDA graph capture, and KV-cache profiling). Scaling down aggressively during a brief 30-second lull discards warm prefix caches and forces repeated cold-start stalls when the next conversational wave arrives.

InferGrid therefore needs an autoscaler that reacts directly to vLLM's true saturation signals early enough to absorb cold-start latency, while resisting scale-down thrashing.

## Decision

Deploy **KEDA (`ScaledObject` in `k8s/base/keda-scaledobject.yaml`)** querying Prometheus directly on two inference-native vLLM metrics, paired with a conservative scale-down stabilization window:

- **Target:** `vllm` Deployment (`minReplicaCount: 2`, `maxReplicaCount: 6` locally / configurable in `gpu-prod`), with `pollingInterval: 10` (paired with a 5–10 s Prometheus scrape interval).
- **Trigger 1 — Waiting Queue Depth (`metricType: Value`):** PromQL `max(vllm:num_requests_waiting)` with `threshold: "4"`. Under Kubernetes HPA's default 10% tolerance band (`[0.90, 1.10]`), scaling engages at `> 4.4`, i.e., `>= 5` waiting requests on any replica.
- **Trigger 2 — Cluster KV-Cache Utilization (`metricType: Value`):** PromQL `avg(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc)` (supporting primary vLLM V1 v0.8+ and V0 fallback metrics) with `threshold: "0.72"`. Accounting for HPA's default 10% tolerance (`0.72 * 1.10 = 0.792`), scale-out engages cleanly at `> 0.792` — i.e., **~`0.80` effective average KV utilization**.
- **Scale-Down Stabilization:** `behavior.scaleDown.stabilizationWindowSeconds: 180` (3 minutes).

### Why These Exact Triggers, `metricType: Value`, and Thresholds Work Together

1. **Why `metricType: Value` Is Mandatory for Pre-Aggregated PromQL:** KEDA's Prometheus scaler defaults to `metricType: AverageValue`. When passed to Kubernetes HPA as an external `AverageValue` metric, HPA divides the scalar returned by PromQL by `currentReplicas` before comparing against `threshold` — causing `avg(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc)` of `0.80` across 2 replicas to appear as `0.40` per pod and silently suppressing scale-out! Explicitly setting `metricType: Value` instructs HPA to compare the pre-aggregated cluster scalar directly against `threshold`, so both `max(...)` and `avg(...)` behave correctly at any replica count.
2. **Layered Control Hierarchy with the Router (Including HPA 10% Tolerance):** Setting the KV trigger threshold to `"0.72"` (so HPA engages at `> 0.792`, ~`0.80` effective) sits deliberately *below* the router's dynamic pressure-clamping threshold (`0.85`) and quadratic saturation penalty threshold (`0.90`):
   - `0.00 – 0.79`: Steady-state operation; router optimizes prefix locality freely.
   - `> 0.792` (~`0.80` effective avg KV) or `>= 5` max waiting requests: KEDA initiates scale-out immediately, absorbing the 30–90 s GPU startup lead time *before* the cluster hits memory saturation.
   - `>= 0.85`: Router idempotently clamps shadow LRU capacity on pressured replicas so prefix routing stays accurate.
   - `> 0.90`: Router applies its quadratic saturation barrier to shed hotspot load across existing replicas while newly scheduled pods finish loading weights.
   - `>= 0.95`: `VllmKVCacheSaturation` Alertmanager rule fires as an operational backstop.
3. **`max()` for Waiting Queue vs. `avg()` for KV Utilization:**
   - Using `max(vllm:num_requests_waiting)` (`threshold: "4"`, engaging at `>= 5`) ensures that even if a single replica experiences a severe localized queue buildup (e.g., from a Zipfian prefix spike), KEDA catches it immediately rather than letting `avg()` dilute the signal across sibling pods.
   - Using `avg(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc)` (`threshold: "0.72"`, engaging at `> 0.792`) captures true fleet-wide VRAM KV-cache pressure without over-provisioning on a transient single-pod spike that the router's quadratic shedding can already absorb.
4. **Why `minReplicaCount: 2` and `stabilizationWindowSeconds: 180`:**
   - Maintaining at least 2 replicas preserves high availability alongside `PodDisruptionBudget` (`minAvailable: 1`) and guarantees the router always has at least one sibling replica to absorb shed traffic during a hotspot or rolling upgrade.
   - Holding scaled-out replicas for `180s` after load subsides avoids "sawtooth" scale-down/scale-up churn, preserving warm prefix caches across multi-turn human pause intervals and avoiding wasted 30–90 s weight reloads.

## Alternatives Considered

### Alternative 1: Native Kubernetes CPU / Memory HPA
- **Pros:**
  - Built into Kubernetes with zero additional CRDs or operators.
- **Cons:**
  - **Completely blind to GPU saturation:** vLLM pods exhaust GPU VRAM and accumulate massive waiting queues while host CPU utilization remains low and flat. CPU HPA fails to trigger until requests are already timing out, violating TTFT SLOs.

### Alternative 2: Kubernetes HPA + `prometheus-adapter` (Custom Metrics API)
- **Pros:**
  - Uses standard `autoscaling/v2` `HorizontalPodAutoscaler` manifests directly.
- **Cons:**
  - Requires deploying and maintaining `prometheus-adapter`, `APIService` TLS aggregation wiring, and fragile regex-based metric-discovery rules in a ConfigMap.
  - KEDA's `ScaledObject` expresses arbitrary PromQL aggregations (`max(...)`, `avg(...)`) declaratively alongside the workload manifest, integrates cleanly with ArgoCD sync waves (Wave 1 KEDA -> Wave 2 `ScaledObject`), and supports optional scale-to-zero in non-production GPU pools.

### Alternative 3: Scaling Purely on NVIDIA DCGM SM Utilization (`DCGM_FI_DEV_GPU_UTIL`)
- **Pros:**
  - Hardware-level metric directly from `dcgm-exporter`.
- **Cons:**
  - **Poor correlation with LLM SLO saturation:** Autoregressive decode is memory-bandwidth-bound (300 GB/s GDDR6 on NVIDIA L4; HBM on datacenter A100/H100 GPUs), so even a small batch (`running = 1` or `2`) can spike reported GPU utilization to 80–95% while ample KV-cache capacity and headroom remain — causing unnecessary over-scaling. Conversely, a pod trapped in KV exhaustion or CPU/Python scheduling stalls can show dipping SM utilization while waiting queues explode. vLLM engine telemetry (`num_requests_waiting`, `kv_cache_usage_perc` / `gpu_cache_usage_perc`) directly measures inference saturation.

### Alternative 4: Fast Scale-Down (`stabilizationWindowSeconds: 30`)
- **Pros:**
  - Reclaims pods faster after isolated bursts.
- **Cons:**
  - Conversational AI traffic naturally pauses for 30–120 seconds between user turns. Scaling down after 30 seconds destroys warm prefix caches and forces clients onto cold replicas or triggers 30–90 s model reloads on the next turn.

## Consequences & Trade-offs

- **Positive:** Scales directly on the true physical constraints of LLM serving (GPU VRAM KV-cache pressure and request queueing); coordinates seamlessly with the router's `0.85` / `0.90` thresholds and Kubernetes `EndpointSlice` discovery; works identically on both `local-kind` (simulator) and `gpu-prod` (real L4 vLLM).
- **Trade-off (Operator Dependency & Scrape Lag):** Requires KEDA installed in the cluster (ordered via ArgoCD Sync Wave `1` before Wave `2` workloads) and inherits ~15–30 s of detection lag (5–10 s Prometheus scrape + `pollingInterval: 10` KEDA poll + HPA sync) on top of pod cold start. Triggering early at `> 0.792` (~`0.80` effective KV utilization via `threshold: "0.72"`) explicitly budgets for this control-loop lag.
- **Trade-off (GPU Node Capacity Ceiling):** In `gpu-prod`, scaling beyond the number of provisioned L4 worker nodes leaves extra pods `Pending` unless paired with a cloud node autoscaler. InferGrid intentionally caps `gpu_worker_count` in Terraform to guarantee strict cloud budget control (`ADR-005`), while setting `maxReplicaCount` appropriately per overlay.

## Verification Criteria

1. `kubectl kustomize k8s/overlays/local-kind` and `kubectl kustomize k8s/overlays/gpu-prod` render `keda-scaledobject.yaml` (with `metricType: Value`, `pollingInterval: 10`, and V1/V0 PromQL fallback) cleanly and pass `kubeconform` schema validation.
2. Running the `burst-autoscale` benchmark driver against the `local-kind` cluster pushes `max(vllm:num_requests_waiting) >= 5` and/or `avg(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc) > 0.792`, verifying that:
   - KEDA scales the `vllm` Deployment above `minReplicaCount: 2`.
   - The router's `EndpointSlice` informer detects the new ready pods automatically without restart.
   - After load ends, replicas do not scale down before the `180s` stabilization window elapses.
