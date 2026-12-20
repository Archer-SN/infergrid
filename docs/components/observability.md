# InferGrid Observability Stack (`observability/`)

InferGrid treats observability as a **first-class control-plane input**, not an afterthought. The same Prometheus telemetry that powers operator Grafana dashboards and Alertmanager pages also drives KEDA's autoscaling loop and validates the Go router's internal shadow prefix-cache model against real vLLM engine counters.

For the autoscaling design rationale behind our Prometheus metrics and thresholds, see [ADR-003: KEDA Autoscaling on KV-Cache & Queue Depth](../adr/ADR-003-keda-kv-queue-autoscaling.md) and [docs/architecture.md](../architecture.md).

---

## 1. Telemetry Architecture

```mermaid
flowchart LR
    subgraph DataPlane["infergrid Namespace"]
        Router["infergrid-router (:9090/metrics)\n+ OTLP gRPC exporter"]
        VLLM["vLLM / Simulator Pods (:8000/metrics)"]
    end

    subgraph GPUHost["GPU Worker Nodes (gpu-prod)"]
        DCGM["NVIDIA DCGM Exporter (:9400/metrics)"]
    end

    subgraph Obs["observability Namespace"]
        Prom["Prometheus (5s scrape, 10s rule eval)"]
        Graf["Grafana (2 Provisioned Dashboards)"]
        OTel["OTel Collector (:4317/:4318)"]
        Jaeger["Jaeger UI (:16686)"]
    end

    KEDA["KEDA ScaledObject (10s poll)"]

    Router --> Prom
    VLLM --> Prom
    DCGM --> Prom
    Prom --> Graf
    Prom --> KEDA
    Router -->|OTLP Traces| OTel --> Jaeger --> Graf
```

### Why a 5-Second Scrape Interval?
Traditional web services often scrape Prometheus every 30–60 seconds. In LLM serving, traffic bursts can fill a 14 GB NVIDIA L4 KV-cache pool in under 15 seconds. Pairing a **5 s Prometheus scrape interval** (`observability/prometheus/prometheus.yaml`) with KEDA's **`pollingInterval: 10`** keeps end-to-end scale-out detection latency inside ~15–30 seconds rather than >60 seconds. Meanwhile, the Go router scrapes vLLM `/metrics` directly every `250–500 ms` so per-request load-shedding reacts in sub-second time without waiting for Prometheus ingestion.

---

## 2. Prometheus Scraping & Alerting Rules

### Scrape Targets (`observability/prometheus/prometheus.yaml`)
1. **`kubernetes-pods` (annotation-driven):** Automatically discovers every pod annotated with `prometheus.io/scrape: "true"`, covering both `infergrid-router` (`:9090/metrics`) and `vllm` / `infergrid-simulator` (`:8000/metrics`) across scale-up and scale-down events with zero manual static target lists.
2. **`dcgm-gpu-nodes` (node label-driven):** Automatically scrapes `:9400/metrics` on every Kubernetes node labeled `accelerator: nvidia-*` (applied by Ansible's `k3s_cluster` role on GCP L4 workers), capturing GPU SM utilization, GDDR6 memory bandwidth, framebuffer VRAM, temperature, power draw, and hardware XID errors.

### Alert Rules (`observability/prometheus/alert-rules.yaml`)
Every alert includes a `runbook_url` linking directly to the corresponding remediation procedure in `docs/runbooks/`:

| Alert | PromQL Expression | For | Severity | Why This Threshold |
| :--- | :--- | :---: | :---: | :--- |
| `VllmKVCacheSaturation` | `(vllm:kv_cache_usage_perc{namespace="infergrid"} or vllm:gpu_cache_usage_perc{namespace="infergrid"}) > 0.90` | `2m` | `warning` | Matches the Go router's `kv_saturation_threshold = 0.90`. Sustained >90% means KEDA hasn't caught up and KV preemptions are imminent. |
| `VllmTTFTBreach` | `histogram_quantile(0.99, sum by (le, policy) (rate(infergrid_router_ttft_seconds_bucket[5m]))) > 1.0` | `2m` | `warning` | Catches interactive user-facing TTFT tail degradation caused by cold prefix misses, queue buildup, or GPU throttling. |
| `VllmPreemptionsActive` | `sum by (pod) (rate(vllm:num_preemptions_total{namespace="infergrid"}[5m])) > 0` | `1m` | `critical` | Any sustained preemption rate means vLLM is evicting active sequences mid-generation, multiplying wasted compute and exploding tail latency. |
| `RouterAllBackendsUnhealthy` | `count(infergrid_router_circuit_breaker_state == 0) == 0 or absent(infergrid_router_circuit_breaker_state == 0)` | `30s` | `critical` | Zero healthy replicas remain; `/readyz` is failing and clients are receiving HTTP `503`. |
| `GpuXidErrorDetected` | `increase(DCGM_FI_DEV_XID_ERRORS[5m]) > 0` | `0m` | `critical` | Hardware/driver XID errors require immediate node cordoning and `dmesg` / `nvidia-smi` inspection before silent corruption or hangs occur. |

> **vLLM V1 & V0 Compatibility:** All PromQL queries for KV-cache utilization use `(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc)` so dashboards, alerts, and KEDA work seamlessly across both vLLM V1 (`v0.8+` default) and legacy vLLM V0 deployments.

---

## 3. Provisioned Grafana Dashboards

Dashboards are stored as version-controlled JSON in `observability/grafana/dashboards/`, packaged via Kustomize `configMapGenerator`, and auto-provisioned by Grafana on startup (zero manual clicking required). Both dashboards follow a top-down hierarchy (**KPI Stat row -> Time-Series trends -> Detailed breakdown tables**):

### Dashboard 1: Inference & KV-Aware Routing Overview (`infergrid-routing-overview.json`)
Built around the **RED method** (Rate, Errors, Duration) plus prefix-routing validation:
- **KPI Row:** Request rate (RPS), p99 TTFT (green `<0.5s`, yellow `<1.0s`, red `>=1.0s`), Actual vLLM Prefix-Cache Hit Rate, and count of healthy replicas (`circuit_breaker_state == 0`).
- **Latency Trends:** TTFT p50/p95/p99 and TPOT p50/p95 broken out by `policy` so operators can compare `round-robin`, `least-queue`, and `prefix-kv-aware` side-by-side live.
- **Shadow Model Validation:** Overlays `infergrid_router_predicted_prefix_match_ratio` directly against `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total` — making shadow LRU drift immediately visible if `max_blocks_per_replica` is mis-sized for a GPU.
- **Traffic & Health:** Per-replica RPS + `infergrid_router_backend_inflight`, sub-millisecond router decision p99 + 5xx error ratio, and a live circuit-breaker status table (`CLOSED` / `OPEN` / `HALF-OPEN`).

### Dashboard 2: vLLM Engine & NVIDIA GPU Hardware (`infergrid-gpu-vllm-engine.json`)
Built around the **USE method** (Utilization, Saturation, Errors) across both the inference engine and physical GPU hardware:
- **KPI Row:** Cluster average KV-cache utilization, peak waiting queue depth, active preemptions/min, and 5-minute GPU XID error count.
- **Engine Internals:** Per-pod KV-cache utilization, running vs. waiting queue depth, and preemption rate.
- **GPU Hardware (DCGM):** SM compute utilization (`DCGM_FI_DEV_GPU_UTIL`), GDDR6 memory copy utilization (`DCGM_FI_DEV_MEM_COPY_UTIL`), framebuffer VRAM used vs. free (`DCGM_FI_DEV_FB_USED` / `DCGM_FI_DEV_FB_FREE`), and GPU temperature (`°C`) + power draw (`W`, NVIDIA L4 72 W TDP).

---

## 4. Distributed Tracing (`observability/tracing/`)

`infergrid-router` exports OTLP gRPC spans to `otel-collector.observability.svc.cluster.local:4317`, which batches and forwards traces to Jaeger (`:16686`):
- `infergrid.request` (Server span): full end-to-end inference request lifecycle.
- `infergrid.route` (Internal child span): records policy, candidate count, winning replica, composite score, and predicted prefix match ratio — proving routing overhead is sub-millisecond.
- `infergrid.upstream_stream` (Client child span): injects W3C `traceparent`/`baggage` headers upstream, annotates the exact `first_token_received` span event with `infergrid.ttft_ms`, and attaches `infergrid.tpot_ms` and `infergrid.output_tokens` on completion.

---

## 5. Local Access & Validation

Validate the entire observability Kustomize bundle offline:
```bash
kubectl kustomize observability/ | head -n 40
```

When running in `kind` or K3s, port-forward each UI:
```bash
kubectl -n observability port-forward svc/grafana 3000:3000      # http://127.0.0.1:3000 (admin / infergrid)
kubectl -n observability port-forward svc/prometheus 9091:9090  # http://127.0.0.1:9091
kubectl -n observability port-forward svc/jaeger 16686:16686    # http://127.0.0.1:16686
```
