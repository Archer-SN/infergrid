# Runbook 04: SLO Degradation & Routing Failure Triage

**Associated Alerts:** `VllmTTFTBreach`, `RouterAllBackendsUnhealthy` (`observability/prometheus/alert-rules.yaml`)
**SLO Targets:** Interactive `TTFT <= 500 ms` (local sim: `250 ms`), `TPOT <= 50 ms` (local sim: `35 ms`), error rate `< 0.5%`.

---

## 1. Triage Decision Tree

```mermaid
flowchart TD
    Alert["Alert Fired: VllmTTFTBreach or RouterAllBackendsUnhealthy"] --> CheckReady{"Router /readyz == 200\nand >=1 Closed Breaker?"}
    CheckReady -->|No| AllDown["All Backends Unhealthy (503)\nCheck vLLM pod status, EndpointSlices,\nand router RBAC/network"]
    CheckReady -->|Yes| CheckPrefix{"Actual vLLM Prefix Hit Rate\nDropped Below Expected?"}
    CheckPrefix -->|Yes| PrefixMiss["Cold Prefill Storm:\nCheck policy header, shadow LRU size,\nor prompt mutation upstream"]
    CheckPrefix -->|No| CheckQueue{"vllm:num_requests_waiting > 0\nor KV Usage > 90%?"}
    CheckQueue -->|Yes| Saturated["Cluster Capacity Saturated:\nFollow Runbook 02 (KV/KEDA Scaling)"]
    CheckQueue -->|No| CheckGPU{"DCGM GPU Temp > 82C or\nRouter Decision p99 > 5ms?"}
    CheckGPU -->|Yes| HW["Thermal Throttling / Host Contention:\nInspect DCGM clocks, power, and CPU limits"]
    CheckGPU -->|No| Trace["Inspect Jaeger Trace (infergrid.request):\nIsolate route vs upstream_stream TTFB"]
```

---

## 2. Diagnostic Commands by Failure Mode

### Case A: `RouterAllBackendsUnhealthy` (HTTP `503` Storm)
```bash
# 1. Inspect vLLM pods and recent events
kubectl -n infergrid get pods,endpointslices -o wide
kubectl -n infergrid get events --sort-by=.lastTimestamp | tail -n 20

# 2. Check router logs for RBAC / discovery / circuit-breaker transitions
kubectl -n infergrid logs -l app.kubernetes.io/name=infergrid-router --tail=80

# 3. Verify router ServiceAccount can still watch EndpointSlices
kubectl auth can-i watch endpointslices.discovery.k8s.io \
  --as=system:serviceaccount:infergrid:infergrid-router -n infergrid
```
- If all vLLM pods are `Running` & `Ready` yet circuit breakers are `OPEN (1)`, verify network policy / kube-proxy / CNI connectivity from the router pod to vLLM pod IPs on `:8000/health`.
- Once upstream health returns, circuit breakers automatically transition `Open -> HalfOpen` after exponential backoff (`2s`..`30s`), send a single probe, and recover to `Closed (0)` without restarting the router.

### Case B: `VllmTTFTBreach` — High p99 TTFT with Healthy Pods
1. **Check whether clients overrode `X-InferGrid-Policy`:**
   Query Prometheus:
   ```promql
   sum by (policy) (rate(infergrid_router_requests_total[5m]))
   ```
   If traffic shifted to `round-robin` or `least-queue`, prefix cache locality drops to `~1/N` across replicas.
2. **Compare Router Predicted Prefix Match vs. Actual vLLM APC Hit Rate** (Grafana Dashboard 1, Panel 7):
   - **Both low:** Workload shifted to unique/non-shared prompts (or a client middleware is injecting a per-request timestamp/nonce at byte 0 of the system prompt — breaking vLLM's causal prefix hash chain!).
   - **Router predicted high, vLLM actual low:** Router's `prefix.max_blocks_per_replica` is larger than vLLM's actual GPU KV pool, causing router to assume evicted blocks are still resident. Reduce `max_blocks_per_replica` in `infergrid-router-config`.
3. **Inspect Distributed Traces in Jaeger (`:16686`):**
   Filter service `infergrid-router`, sort by longest duration, and open a slow `infergrid.request` trace:
   - Check `infergrid.route` duration: should be `< 1 ms`. If elevated, check router CPU throttling (`limits.cpu`).
   - Check `infergrid.upstream_stream` -> `first_token_received` event (`infergrid.ttft_ms`): isolates exact prefill + queueing delay on the winning `replica`.
4. **Check GPU Thermal / Power Throttling (on `gpu-prod`):**
   Inspect Grafana Dashboard 2 (`DCGM_FI_DEV_GPU_TEMP`, `DCGM_FI_DEV_POWER_USAGE`, `DCGM_FI_DEV_SM_CLOCK`). NVIDIA L4 throttles clocks near `85 °C` or `72 W` TDP sustained load.

---

## 3. Verifying Recovery via Failure Drill

Run InferGrid's automated chaos drill (`scripts/chaos-drill.sh`) after any routing or resilience change to verify that killing a replica mid-traffic triggers clean failover without cascading errors:
```bash
./scripts/chaos-drill.sh
```
