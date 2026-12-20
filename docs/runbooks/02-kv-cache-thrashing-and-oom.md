# Runbook 02: KV-Cache Thrashing, Preemptions & CUDA OOM Triage

**Associated Alerts:** `VllmKVCacheSaturation`, `VllmPreemptionsActive` (`observability/prometheus/alert-rules.yaml`)
**Severity:** `warning` (saturation >90%) -> `critical` (active preemptions >0/s)

---

## 1. Symptoms & Root Cause

In vLLM PagedAttention, every active sequence allocates fixed-size KV-cache blocks inside the GPU VRAM pool (`~14–14.5 GB` on a 24 GB GDDR6 NVIDIA L4 serving `Qwen/Qwen2.5-7B-Instruct-AWQ` at `--gpu-memory-utilization 0.90`).

When concurrent prompt + decode lengths exceed the physical KV block pool:
1. **85–90% KV Utilization:** `infergrid-router` calls `ApplyKVPressure()` to trim cold shadow-LRU blocks, and at `> 90%` applies the quadratic saturation penalty (`2.0 * ((u - 0.90) / 0.10)^2`) to shed new requests onto cooler replicas.
2. **~80%+ Cluster Average (effective):** KEDA's `vllm-kv-queue-scaler` triggers scale-out (threshold `0.72` with 10% HPA tolerance -> engages `> 0.792`).
3. **>95–100% KV Utilization:** vLLM runs out of free physical blocks and **preempts** running sequences (recomputing or swapping KV blocks to CPU RAM), incrementing `vllm:num_preemptions_total` and spiking p99 TTFT/TPOT by 3–10×.
4. **Hard CUDA OOM:** If `--gpu-memory-utilization` is set too high (leaving insufficient headroom for PyTorch activation buffers / CUDA graphs), the container crashes with `torch.OutOfMemoryError` and enters `CrashLoopBackOff`.

---

## 2. Immediate Diagnosis (< 2 Minutes)

```bash
# 1. Check live per-pod KV-cache utilization, waiting queue, and preemption counters
for pod in $(kubectl -n infergrid get pods -l app.kubernetes.io/name=vllm -o jsonpath='{.items[*].metadata.name}'); do
  echo "=== ${pod} ==="
  kubectl -n infergrid exec "${pod}" -- sh -c \
    "curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:(kv_cache_usage_perc|gpu_cache_usage_perc|num_requests_running|num_requests_waiting|num_preemptions_total)'"
done

# 2. Verify KEDA ScaledObject & HPA status (did scale-out trigger, or are pods Pending GPU?)
kubectl -n infergrid get scaledobject,hpa,pods -l app.kubernetes.io/name=vllm

# 3. Check whether router saturation shedding is distributing traffic evenly
kubectl -n infergrid logs -l app.kubernetes.io/name=infergrid-router --tail=50
```

### Decision Matrix

| Observation | Likely Cause | Action |
| :--- | :--- | :--- |
| **One pod >92%, other pods <60%** | Hot-tenant Zipfian skew + `prefix_weight` overpowering `kv_weight` | Lower `scoring.kv_saturation_threshold` (e.g. `0.85`) or raise `scoring.saturation_penalty` (e.g. `3.0`) in `infergrid-router-config` and roll router. |
| **All pods >90%, KEDA HPA at `maxReplicas` or new pods `Pending`** | Cluster is GPU-capacity-bound | Provision an additional GPU worker via Terraform + Ansible (`gpu_worker_count + 1`) or shed traffic upstream with rate limiting. |
| **All pods >90%, KEDA HPA did NOT scale out** | Prometheus unreachable from KEDA or `metricType` misconfigured | Run `kubectl -n infergrid describe scaledobject vllm-kv-queue-scaler` and verify `metricType: Value` and `prometheus.observability.svc:9090` connectivity. |
| **Pod `CrashLoopBackOff` with `CUDA out of memory`** | `--gpu-memory-utilization` too aggressive or `--max-model-len` too large for 24 GB L4 | Lower `--gpu-memory-utilization` from `0.90` to `0.85` and/or cap `--max-model-len` to `4096`–`6144` in `k8s/overlays/gpu-prod/patch-vllm-gpu.yaml`. |
| **Router predicted prefix match high, actual vLLM APC hit rate low** | Router `max_blocks_per_replica` oversized vs actual GPU KV pool | Tune `prefix.max_blocks_per_replica` down in `patch-router-gpu.yaml` to match vLLM's startup log line `GPU KV cache size: <N> tokens` (`/ 16`). |

---

## 3. Mitigation & Verification

After applying a config/Kustomize fix via Git (ArgoCD) or `kubectl apply -k`:
1. Confirm `rate(vllm:num_preemptions_total[5m]) == 0` in Grafana (`InferGrid — vLLM Engine & NVIDIA GPU Hardware`).
2. Confirm per-pod `vllm:kv_cache_usage_perc` stabilizes below `0.85`.
3. Re-run a quick smoke sweep with `infergrid-bench compare --concurrencies 8 --requests 32` to verify `0.0%` error rate and SLO Goodput recovery.
