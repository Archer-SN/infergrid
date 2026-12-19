# ADR-004: Faithful vLLM Simulator for Zero-Cost Deterministic CI and Local Verification

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

End-to-end verification of a KV-cache-aware inference platform involves tightly coupled interactions across the Go router, Kubernetes `EndpointSlice` discovery, Prometheus scraping, Alertmanager rules, Grafana dashboards, KEDA autoscaling, OpenTelemetry tracing, and async load generators.

Running all development loops, pull-request CI pipelines, fault-injection drills, and policy A/B/C comparisons on real multi-GPU cloud nodes introduces three severe obstacles:

1. **Prohibitive Cost & Quota Friction:** Keeping 2–4 cloud GPU nodes running for continuous development and GitHub Actions CI quickly consumes hundreds of USD per month, and standard GitHub-hosted CI runners have no GPUs.
2. **Slow Feedback Loops:** Provisioning GPU VMs, pulling multi-gigabyte container images, and loading LLM weights adds 5–15 minutes per test cycle.
3. **Weak Testability of Edge Failure Modes:** Deterministically triggering exact KV-cache preemption boundaries, controlled HTTP 500 storms for circuit-breaker state transitions, or repeatable stale-scrape scenarios on live GPU kernels is noisy and slow.

At the same time, trivial HTTP stubs that sleep for a fixed 50 ms and return hardcoded Prometheus gauges fail to exercise InferGrid's defining mechanics: Automatic Prefix Caching speedup, bounded KV-block LRU eviction, and memory-pressure preemption cascades.

## Decision

Build and maintain a **faithful vLLM simulator (`simulator/`, Python `FastAPI` + `uvicorn` + `prometheus_client`)** that implements vLLM's exact OpenAI HTTP/SSE contract, exact `vllm:*` Prometheus exposition, and mechanistic block-level KV-cache physics. Deploy it as the backend in `k8s/overlays/local-kind/` and local scripts (`scripts/run-local-benchmark.sh`, `scripts/e2e-local.sh`) for deterministic zero-cost verification prior to real GCP L4 GPU validation (`ADR-005`).

### Fidelity Mechanisms Implemented in `simulator/`

1. **Exact OpenAI HTTP/SSE & `vllm:*` Prometheus Contract:**
   - Endpoints: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /health`, and `GET /metrics`.
   - Exposes exact vLLM V1 (v0.8+ default) and V0-compatible metric names:
     - `vllm:kv_cache_usage_perc` (primary vLLM V1 metric, plus optional V0 compatibility alias `vllm:gpu_cache_usage_perc` for full dashboard/alert compatibility)
     - `vllm:num_requests_running`
     - `vllm:num_requests_waiting`
     - `vllm:num_preemptions_total`
     - `vllm:prefix_cache_queries_total`
     - `vllm:prefix_cache_hits_total`
     - `vllm:time_to_first_token_seconds`
     - `vllm:time_per_output_token_seconds`
     - `vllm:e2e_request_latency_seconds`
   - Because the wire protocol and Prometheus metric schema are identical to real vLLM, the **unmodified** Go router, Prometheus scrape configs, Alertmanager rules, Grafana dashboards, KEDA `ScaledObject`, and Python benchmark suite run identically across `local-kind` and `gpu-prod`.
2. **Block-Level KV-Cache Pool & LRU Prefix Physics (`kv_cache.py`):**
   - Models a bounded `total_kv_blocks` pool (default `256` blocks, `tokens_per_block = 16`) split between refcounted active-request blocks and an `OrderedDict` LRU of idle cached prefix blocks.
   - Hashes prefixes with the same 64-byte chained FNV-1a scheme as the Go router — preserving vLLM's causal block-hash invariant (whereas real vLLM hashes 16-token integer token-ID blocks).
   - **Prefill latency (TTFT):** Scales with *uncached* prompt tokens (`base_overhead_ms + uncached_tokens * prefill_ms_per_token`) plus waiting-queue delay (`asyncio.Semaphore(max_num_seqs)`). A 90% prefix cache hit cuts prefill compute by ~90%, matching real vLLM APC behavior.
   - **Decode latency (TPOT / ITL):** Streams SSE chunks (`data: {"id":...,"choices":[{"delta":{"content":"..."}}]}` ending with `data: [DONE]`) paced at `base_itl_ms * (1 + batch_contention_factor * running)`.
   - **Preemption physics:** When KV utilization exceeds `0.95` or active requests exhaust free blocks, idle cached prefix blocks are evicted in LRU order first; if active blocks still exceed `total_kv_blocks`, the engine triggers `PreemptionRequired`, pauses/re-queues the newest request, and increments `vllm:num_preemptions_total`.
3. **Deterministic Chaos Hooks (Disabled in `gpu-prod`):**
   - Optional environment flags (such as `SIM_INJECT_ERROR_RATE`, artificial slow prefill, or elevated KV pressure) allow unit and integration tests to deterministically exercise circuit breakers, pre-first-byte retries, stale-metric penalties, and KEDA scale-out triggers in seconds.

## Alternatives Considered

### Alternative 1: Running Real vLLM in CPU Mode (or a Tiny CPU Model via `llama.cpp`) in CI
- **Pros:**
  - Executes real tokenizers and real neural network weights.
- **Cons:**
  - **Resource starvation on laptops and 2-core CI runners:** Running 3–6 concurrent inference pods plus Prometheus, Grafana, KEDA, and the Go router on CPU exhausts memory and CPU threads, turning latency measurements into host-scheduler noise.
  - **Incomplete GPU KV-cache parity:** CPU backends do not faithfully reproduce GPU PagedAttention VRAM block limits (GDDR6 on NVIDIA L4; HBM on A100/H100), fast batched decode contention, or realistic `vllm:kv_cache_usage_perc` preemption dynamics at controlled latencies.

### Alternative 2: Static Mock HTTP Server (Fixed Latency Sleep + Hardcoded Metrics)
- **Pros:**
  - Minimal implementation effort (~50 lines of code).
- **Cons:**
  - **Cannot validate the router's core value proposition:** Without real prefix-hit prefill speedup, dynamic KV utilization growth, LRU eviction, and preemption cascades, `prefix-kv-aware` produces identical latency to `round-robin`, leaving the entire scoring math and dynamic LRU untested in E2E runs.

### Alternative 3: Cloud-Only GPU Testing on GCP L4 for All Verification
- **Pros:**
  - Real CUDA kernels, real GDDR6 (300 GB/s) memory bandwidth on L4, and real NVIDIA DCGM hardware metrics on every run.
- **Cons:**
  - **Incompatible with CI and budget discipline:** Slow spin-up (minutes per run), high cost if run per commit, and inaccessible to contributors running on CPU-only laptops.

## Consequences & Trade-offs

- **Positive:** Enables zero-cost, sub-minute deterministic CI and local `kind` E2E verification (compatible with both Podman and Docker hosts) of every control-plane, observability, KEDA, and benchmark invariant before spending cloud GPU credits.
- **Trade-off (Explicit Fidelity Boundaries):** The simulator is a **mechanistic analytical model**, not a CUDA kernel emulator. Specifically, it does *not* simulate:
  - Real BPE tokenizer edge cases (e.g., byte-vs-token boundary drift across multilingual UTF-8 prompts).
  - Real chunked-prefill micro-batching interference between concurrent prefill and decode forward passes on GPU SMs.
  - CUDA allocator fragmentation, PCIe/NVLink host-device swap latency, or NVIDIA DCGM hardware metrics (SM utilization, VRAM temperature, power throttling, XID errors).
- **Mitigation:** InferGrid explicitly separates **algorithmic/control-plane verification** (run continuously on the simulator in CI and `local-kind`) from **hardware performance validation** (run on real GCP NVIDIA L4 GPUs with real `vllm/vllm-openai` and `dcgm-exporter` as documented in `ADR-005`).

## Verification Criteria

1. `simulator/tests/test_kv_cache.py` passes under `uv run pytest -v`, verifying repeated-prefix cache hits, LRU eviction at `total_kv_blocks`, and `PreemptionRequired` triggering under active-block exhaustion.
2. `simulator/tests/test_app.py` verifies valid OpenAI SSE streaming, measurable TTFT speedup on repeated prefixes, exact exposition of all `vllm:*` Prometheus metric names on `/metrics`, and deterministic `SIM_INJECT_ERROR_RATE` fault injection.
3. `scripts/run-local-benchmark.sh` and `scripts/e2e-local.sh` (on `kind`) verify end-to-end compatibility with the Go router, Prometheus, KEDA, and `infergrid-bench compare`, confirming statistically lower p99 TTFT and higher SLO goodput for `prefix-kv-aware` vs. `round-robin`.
