# InferGrid Faithful vLLM Simulator (`simulator/`)

The InferGrid simulator (`infergrid-sim`) is a lightweight, deterministic Python `FastAPI` + `uvicorn` + `prometheus_client` service that faithfully reproduces vLLM's OpenAI HTTP/SSE wire protocol, exact `vllm:*` Prometheus telemetry, and PagedAttention block-level KV-cache physics on CPU-only developer laptops and CI runners.

For system-wide context and the architectural rationale behind splitting Go routing from Python simulation, see [docs/architecture.md](../architecture.md), [ADR-001](../adr/ADR-001-go-router-python-bench-sim.md), and [ADR-004](../adr/ADR-004-faithful-vllm-simulator.md).

---

## 1. Why the Simulator Exists (`ADR-004`)

Verifying an LLM inference control plane requires exercising tightly coupled feedback loops across the Go router's prefix trie, live `500ms` Prometheus scrapes, quadratic saturation shedding, circuit breaking, KEDA autoscaling, and async SSE streaming benchmarks. Relying solely on either real cloud GPUs or trivial fixed-sleep HTTP stubs breaks down:

1. **Why not GPU-only testing:** Keeping multi-node cloud GPUs online for iterative PR development and GitHub Actions CI is prohibitively expensive, slow to provision (5–15 minutes per cold start), and unavailable on GitHub-hosted CI runners.
2. **Why not CPU-mode LLMs (`llama.cpp` / vLLM CPU):** Running 3–6 inference pods alongside Prometheus, Grafana, KEDA, and the Go router on a laptop or 2-core CI runner starves host CPU threads, replacing deterministic scheduling signals with OS thread-scheduler jitter and lacking realistic GPU KV-block capacity boundaries.
3. **Why not a static fixed-sleep HTTP mock:** A stub that sleeps 50 ms and emits hardcoded gauges cannot exercise InferGrid's core mechanics — Automatic Prefix Caching (APC) prefill speedup, dynamic KV utilization growth under active concurrency, LRU eviction of cold prefixes, or KV exhaustion preemption cascades. Under a static mock, `prefix-kv-aware` and `round-robin` behave identically.

By matching vLLM's **exact HTTP/SSE wire contract**, **exact `vllm:*` Prometheus schema**, and **mechanistic block-level KV-cache physics**, the unmodified Go router, Prometheus scrape configs, Alertmanager rules, Grafana dashboards, KEDA `ScaledObject`, and `infergrid-bench` load generator run identically across `local-kind` and real NVIDIA L4 `gpu-prod` clusters.

---

## 2. Module Architecture & Request Lifecycle

The `infergrid_sim` package forms a strict directed acyclic graph (DAG) with isolated per-instance state (`create_app(cfg)` creates a fresh `InferenceEngine`, `KVCachePool`, and `CollectorRegistry`), enabling race-free parallel tests without global singletons.

```mermaid
flowchart TD
    App["app.py\n(FastAPI routes, SSE formatting,\n_GuardedStreamingResponse, CLI)"]
    Engine["engine.py\n(Async admission, semaphore queue,\npreemption retries, TTFT/TPOT timing)"]
    KVCache["kv_cache.py\n(Chained 64B FNV-1a chunker,\nKVCachePool active/idle LRU)"]
    Metrics["metrics.py\n(Isolated CollectorRegistry,\nvllm:* V1 + V0 exposition)"]
    Config["config.py\n(SimConfig dataclass,\nSIM_* env loader + validator)"]

    App --> Config
    App --> Engine
    Engine --> Config
    Engine --> KVCache
    Engine --> Metrics
```

### Request Execution Flow

```mermaid
sequenceDiagram
    participant Client as Router / Client
    participant App as app.py (FastAPI)
    participant Eng as InferenceEngine
    participant KV as KVCachePool
    participant Prom as SimMetrics

    Client->>App: POST /v1/chat/completions (stream=true)
    App->>Eng: admit(payload, max_tokens)
    alt SIM_INJECT_ERROR_RATE triggers
        Eng-->>App: InjectedFaultError
        App-->>Client: HTTP 500 OpenAI JSON error
    else normal admission
        Eng->>Prom: num_requests_waiting += 1
        Eng->>Eng: acquire asyncio.Semaphore(max_num_seqs)
        Eng->>Prom: waiting -= 1, running += 1
        Eng->>KV: match_prefix(blocks) + allocate_active(blocks, decode_blocks)
        alt PreemptionRequired
            Eng->>Prom: running -= 1, num_preemptions_total += 1
            Eng->>Eng: release semaphore, sleep preemption_requeue_delay_ms, retry
            Note over Eng,Client: Returns HTTP 503 if preemption_max_wait_ms exceeded
        else allocated
            Eng->>Prom: update kv_cache_usage_perc + prefix_cache_* counters
            Eng-->>App: AdmittedRequest handle
            App-->>Client: HTTP 200 text/event-stream (headers committed)
            Eng->>Eng: sleep prefill_ms (uncached tokens only)
            Eng->>Prom: observe time_to_first_token_seconds
            loop output_tokens
                Eng-->>App: yield token (sleeping itl_ms for tokens 1..N-1)
                App-->>Client: data: {"choices":[{"delta":{"content":...}}]}\n\n
                Eng->>Prom: observe time_per_output_token_seconds
            end
            Eng->>Prom: observe e2e_request_latency_seconds
            Note over App,KV: finally: _GuardedStreamingResponse + stream_tokens release handle
            Eng->>KV: release(handle) -> decode freed, prefix -> idle LRU
            Eng->>Prom: running -= 1, update kv_cache_usage_perc
        end
    end
```

### Two Subtle Correctness Guards in `app.py`

1. **Admission before streaming headers commit:** `engine.admit()` executes *before* returning `StreamingResponse`. This guarantees that chaos-injected `500` faults and KV-exhaustion `503` errors are delivered as proper non-200 HTTP responses rather than silent errors inside an already-committed `200 OK` SSE stream — enabling the Go router's pre-first-byte retry and per-replica circuit breaker to react identically to real vLLM.
2. **Leak-proof mid-stream disconnect cleanup (`_GuardedStreamingResponse`):** Starlette's default `StreamingResponse` does not wrap `body_iterator` in `contextlib.aclosing` and can exit via `ClientDisconnect` (ASGI 2.4+ `OSError` on `send()`) before background tasks execute. Subclassing `StreamingResponse` to explicitly `await body_iterator.aclose()` and invoke the idempotent `admitted.release()` inside `__call__`'s `finally:` block ensures that aborting an SSE stream mid-generation *never* leaks active KV blocks, semaphore slots, or `vllm:num_requests_running`.

---

## 3. Block-Level KV-Cache Model (`kv_cache.py`)

### Exact Chained 64-Bit FNV-1a Prefix Parity with the Go Router

`canonicalize_prompt` and `extract_and_chunk` replicate `router/internal/prefix/chunker.go` byte-for-byte and bit-for-bit:

- Canonicalizes `model` (`\x00`-terminated) followed by either `messages` (`role\ncontent\x00`, extracting `"text"` / `"input_text"` parts from multimodal arrays) or `prompt` (string or `\x00`-joined string array), capped at `max_prefix_bytes` (`65536` bytes).
- Slices the canonical byte stream into fixed `block_size_bytes` (`64` bytes $\approx$ `16` BPE tokens) chunks plus one trailing partial chunk if its remainder is $\ge 8$ bytes (`MIN_TRAILING_BLOCK_BYTES = 8`).
- Computes causally chained 64-bit FNV-1a hashes:

$$h(0) = \text{FNV1a}_{64}(\text{block}_0), \qquad h(i) = \text{FNV1a}_{64}\!\left(\text{uint64LE}(h(i-1)) \;\|\; \text{block}_i\right)$$

Because each hash commits causally to all preceding blocks, two requests sharing a long system prompt with different trailing user queries share identical leading block hashes, while two requests with different system prompts and identical trailing user text produce completely disjoint hashes. `tests/test_kv_cache.py` locks this invariant with golden `uint64` hash vectors generated directly by the Go router across chat, multimodal, string/array completion, and multibyte UTF-8 payloads.

### Four Disjoint Physical Block Partitions

`KVCachePool(total_blocks, pinned_blocks)` partitions physical capacity $T = \text{total\_blocks}$ into four mutually disjoint sets:

| Partition | Data Structure | Evictable? | Counts in `usage_ratio()`? | Role |
| :--- | :--- | :---: | :---: | :--- |
| **Pinned blocks** | `pinned_blocks: int` | No | **Yes** | Synthetic chaos pressure (`SIM_INJECT_KV_PRESSURE_BLOCKS`) |
| **Active prefix blocks** | `active_prefix_refs: dict[int, int]` | No | **Yes** | Copy-on-write refcounted prefix blocks pinned by in-flight requests |
| **Active decode blocks** | `active_decode_blocks: int` | No | **Yes** | Non-shared per-request output KV blocks (`ceil(max_tokens / tokens_per_block)`) |
| **Idle cached prefix blocks** | `idle_prefix_cache: OrderedDict[int, None]` | **Yes (LRU)** | **No** | Completed requests' prefix blocks retained for APC hits |

At every quiescent point, the pool maintains two strict invariants:

$$\text{active\_prefix\_refs.keys()} \cap \text{idle\_prefix\_cache.keys()} = \varnothing$$

$$\text{pinned\_blocks} + \underbrace{|\text{active\_prefix\_refs}| + \text{active\_decode\_blocks}}_{\text{active\_blocks}} + |\text{idle\_prefix\_cache}| \le \text{total\_blocks}$$

### Why `usage_ratio()` Excludes Idle Cached Prefix Blocks (Real vLLM PagedAttention Parity)

A subtle but critical property of real vLLM PagedAttention with Automatic Prefix Caching (APC) is that **`vllm:kv_cache_usage_perc` measures active allocated blocks, NOT idle evictable prefix-cache blocks**:

$$\text{usage\_ratio} = \text{clamp}_{[0, 1]}\!\left(\frac{\text{active\_blocks} + \text{pinned\_blocks}}{\text{total\_blocks}}\right)$$

- **Why:** Once a request finishes, its prompt prefix blocks remain cached in VRAM on an evictable LRU queue (`idle_prefix_cache`) so subsequent requests with the same prefix achieve instant cache hits (`cached_prefix_blocks` remains populated). However, those idle blocks can be overwritten in $O(1)$ without stalling or preempting any running request. If idle prefix cache blocks counted toward `kv_cache_usage_perc`, an idle replica with a warm prefix cache would falsely report `0.95` KV utilization — causing KEDA to scale out unnecessarily and the router's quadratic saturation barrier (`> 0.90`) to shed traffic *away* from the warmest replica!
- **Closed-loop interaction under load:** When concurrent active requests (or `SIM_INJECT_KV_PRESSURE_BLOCKS`) drive active blocks past `0.72`–`0.98` of `total_blocks`, `usage_ratio()` rises smoothly toward `1.0`:
  1. Above `0.72` (`> 0.792` effective under HPA 10% tolerance), KEDA scales out additional replicas.
  2. At `>= 0.85`, the Go router's `ApplyKVPressure` idempotently clamps its shadow LRU capacity to reflect increased eviction pressure.
  3. Above `0.90`, the router's quadratic saturation penalty sheds excess traffic to cooler replicas.
  4. At `1.0` (when `active + pinned + requested > total_blocks` with zero evictable idle blocks left), `allocate_active` atomically raises `PreemptionRequired` without mutating pool state.

### Copy-on-Write Refcounting & Leaf-to-Root LRU Eviction

- **Shared active prefixes:** Two concurrent requests sharing a 10-block system prompt increment `active_prefix_refs[h]` from `1` to `2` while occupying only **10 physical blocks** (not 20). When the first finishes, shared blocks remain active until the second completes.
- **Leaf-to-root LRU ordering:** Both `match_prefix` (when touching matched idle blocks) and `release` (when demoting newly unreferenced prefix blocks to idle) push blocks into `idle_prefix_cache` from **deepest suffix toward root (`reversed`)**. Ancestor blocks therefore always sit closer to the MRU end than their descendants: under capacity pressure, `popitem(last=False)` evicts trailing user-query suffixes first while preserving shared system-prompt roots — matching `router/internal/prefix/tracker.go`'s exact eviction invariant.

---

## 4. Latency & Preemption Physics (`engine.py`)

### Prefill Latency (TTFT)

Given canonical prompt byte length $L_{\text{bytes}}$, approximate prompt token count is:

$$N_{\text{prompt}} = \max\!\left(1,\; \left\lceil \frac{L_{\text{bytes}}}{\text{block\_size\_bytes} / \text{tokens\_per\_block}} \right\rceil\right)$$

With $M = \text{match\_prefix}(\text{blocks})$ contiguous cached blocks matched:

$$N_{\text{cached}} = \min\!\left(N_{\text{prompt}},\; M \cdot \text{tokens\_per\_block}\right), \qquad N_{\text{uncached}} = \max\!\left(0,\; N_{\text{prompt}} - N_{\text{cached}}\right)$$

$$\text{prefill\_ms} = \text{base\_prefill\_overhead\_ms} + \text{inject\_extra\_prefill\_ms} + N_{\text{uncached}} \cdot \text{prefill\_ms\_per\_token}$$

- **Worked example (default config):** For a 1,000-token prompt (`base_prefill_overhead_ms = 15 ms`, `prefill_ms_per_token = 0.35 ms`):
  - **Cold miss (0% hit):** $15 + 1000 \times 0.35 = 365\text{ ms}$ prefill compute.
  - **90% prefix hit (100 uncached tokens):** $15 + 100 \times 0.35 = 50\text{ ms}$ prefill compute (~7.3x faster TTFT!).
- Observed `vllm:time_to_first_token_seconds` measures full wall-clock duration from request arrival (including semaphore waiting delay and any preemption requeue delay) until the first output token is emitted.

### Batched Autoregressive Decode Latency (TPOT / ITL)

Token `0` is emitted immediately at the end of prefill. Each subsequent token `1 .. output_tokens - 1` sleeps:

$$\text{itl\_ms} = \text{base\_itl\_ms} \cdot \left(1 + \text{batch\_contention\_factor} \cdot \max(0,\; \text{running} - 1)\right)$$

- At `running = 1` (solo), `itl_ms = 15.0 ms` (~66.7 tok/s).
- At `running = 16` (full continuous batch at default `batch_contention_factor = 0.06`), `itl_ms = 15.0 * (1 + 0.06 * 15) = 28.5 ms` (~35.1 tok/s), faithfully modeling memory-bandwidth contention during concurrent decode steps.

### Queueing & Preemption Behavior

1. **Oversized context fast-fail:** Before queuing or preemption, if a single request requires more unique prefix + decode KV blocks than `total_kv_blocks`, admission immediately raises `ContextLengthExceededError` and returns HTTP `400 Bad Request` (`invalid_request_error`) with zero preemptions (matching real vLLM context-limit validation).
2. **Continuous-batch slot cap:** Requests wait on `asyncio.Semaphore(max_num_seqs)` while incrementing `vllm:num_requests_waiting`. Upon admission, `waiting` decrements and `vllm:num_requests_running` increments.
3. **Preemption retry loop:** If `kv_pool.allocate_active(...)` raises `PreemptionRequired`:
   - `vllm:num_preemptions_total` increments by `1`.
   - The request releases its semaphore slot, decrements `running`, increments `waiting`, and sleeps `preemption_requeue_delay_ms` (default `40 ms`, strictly `> 0`) so in-flight requests can finish and free active KV blocks.
   - If the request still cannot allocate before `preemption_max_wait_ms` (default `15000 ms`) elapses, admission fails cleanly with HTTP `503 Service Unavailable` (`{"error": {"type": "service_unavailable", ...}}`).

---

## 5. Prometheus Metrics Reference (`metrics.py`)

`GET /metrics` serves an isolated `CollectorRegistry` formatted as `text/plain; version=0.0.4; charset=utf-8`. Every metric is pre-bound at startup with labels `model_name="<SIM_MODEL_NAME>", engine="0"`, matching vLLM V1 exposition and decoded verbatim by `router/internal/metrics/parser.go`.

| Metric Name | Type | Semantics | Consumers |
| :--- | :--- | :--- | :--- |
| `vllm:kv_cache_usage_perc` | Gauge | Active KV utilization `(active + pinned) / total_kv_blocks` clamped to `[0, 1]` (vLLM V1 primary) | Go router scorer & `ApplyKVPressure`, KEDA, Grafana, Alertmanager |
| `vllm:gpu_cache_usage_perc` | Gauge | Identical vLLM V0 compatibility alias updated alongside `vllm:kv_cache_usage_perc` | Legacy dashboards & V0 fallback queries |
| `vllm:num_requests_running` | Gauge | In-flight requests currently holding an execution slot and active KV blocks | Go router `EffectiveQueue`, Grafana |
| `vllm:num_requests_waiting` | Gauge | Requests queued on `max_num_seqs` or backed off after KV preemption | Go router `EffectiveQueue`, KEDA queue trigger, Grafana |
| `vllm:num_preemptions_total` | Counter | Cumulative `PreemptionRequired` requeue events under active KV exhaustion | Alertmanager preemption alerts, Grafana |
| `vllm:prefix_cache_queries_total` | Counter | Total prefix blocks queried (`len(prompt_blocks)`, or `1` for short non-empty prompts) | Grafana actual hit-rate panel, Go router scraper |
| `vllm:prefix_cache_hits_total` | Counter | Total contiguous prefix blocks matched from active/idle KV cache (`hits / queries` = exact hit ratio) | Grafana actual hit-rate panel, Go router scraper |
| `vllm:time_to_first_token_seconds` | Histogram | End-to-end TTFT (queue wait + preemption backoff + prefill) in seconds | Grafana TTFT p50/p95/p99 |
| `vllm:time_per_output_token_seconds` | Histogram | Measured inter-token latency (ITL) per decode step in seconds | Grafana TPOT p50/p95/p99 |
| `vllm:e2e_request_latency_seconds` | Histogram | Full request latency from admission start to final token in seconds | Grafana E2E latency |

---

## 6. HTTP / OpenAI API Contract (`app.py`)

| Endpoint | Method | Response | Notes |
| :--- | :--- | :--- | :--- |
| `/v1/chat/completions` | `POST` | JSON (`chat.completion`) or SSE (`chat.completion.chunk` + `data: [DONE]`) | Validates non-empty `messages`; supports `max_tokens` and `max_completion_tokens`; sets `X-InferGrid-Replica` |
| `/v1/completions` | `POST` | JSON (`text_completion`) or SSE (`text_completion` + `data: [DONE]`) | Validates `prompt` (string or list of strings); sets `X-InferGrid-Replica` |
| `/v1/models` | `GET` | OpenAI model list JSON | Advertises `SIM_MODEL_NAME` |
| `/metrics` | `GET` | `text/plain; version=0.0.4; charset=utf-8` | Isolated vLLM V1/V0 Prometheus registry |
| `/health` | `GET` | `200 OK` JSON (`status`, `replica_id`, `model`) | Kubernetes readiness & liveness probe target |

---

## 7. `SIM_*` Configuration Reference (`config.py`)

All parameters are validated in `SimConfig.__post_init__` so invalid settings fail fast at process startup.

| Environment Variable | Type | Default | Constraint | Description |
| :--- | :--- | :--- | :--- | :--- |
| `SIM_MODEL_NAME` | `str` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | non-empty | Model ID returned by `/v1/models`, completions, and Prometheus `model_name` label |
| `SIM_REPLICA_ID` | `str` | host hostname (or `sim-0`) | non-empty | Replica identifier emitted in `/health` and `X-InferGrid-Replica` |
| `SIM_HOST` | `str` | `0.0.0.0` | non-empty | Bind interface for `uvicorn` |
| `SIM_PORT` | `int` | `8000` | `[1, 65535]` | Listen port matching vLLM default |
| `SIM_TOTAL_KV_BLOCKS` | `int` | `256` | `>= 1` | Total physical KV blocks in `KVCachePool` |
| `SIM_BLOCK_SIZE_BYTES` | `int` | `64` | `>= 8` | Prefix chunk stride in bytes (must match router `prefix.block_size_bytes`) |
| `SIM_MAX_PREFIX_BYTES` | `int` | `65536` | `>= block_size_bytes` | Maximum prompt bytes canonicalized per request (matches router default) |
| `SIM_TOKENS_PER_BLOCK` | `int` | `16` | `>= 1` | Approximate tokens per KV block (used for prompt token & decode block sizing) |
| `SIM_MAX_NUM_SEQS` | `int` | `16` | `>= 1` | Maximum concurrent running requests (continuous-batching semaphore size) |
| `SIM_BASE_PREFILL_OVERHEAD_MS` | `float` | `15.0` | finite, `>= 0` | Fixed per-request prefill floor (kernel launch + attention overhead) |
| `SIM_PREFILL_MS_PER_TOKEN` | `float` | `0.35` | finite, `>= 0` | Prefill compute cost per *uncached* prompt token |
| `SIM_BASE_ITL_MS` | `float` | `15.0` | finite, `>= 0` | Uncontended inter-token decode latency per generated token |
| `SIM_BATCH_CONTENTION_FACTOR` | `float` | `0.06` | finite, `>= 0` | Linear decode slowdown per additional concurrent running request |
| `SIM_PREEMPTION_REQUEUE_DELAY_MS` | `float` | `40.0` | finite, `> 0` | Backoff delay before retrying KV allocation after `PreemptionRequired` |
| `SIM_PREEMPTION_MAX_WAIT_MS` | `float` | `15000.0` | finite, `>= 0` | Max total time spent retrying KV allocation before returning HTTP `503` |
| `SIM_DEFAULT_MAX_TOKENS` | `int` | `32` | `1 <= v <= max_output_tokens` | Output token count used when caller omits `max_tokens` |
| `SIM_MAX_OUTPUT_TOKENS` | `int` | `512` | `>= default_max_tokens` | Hard upper clamp on `max_tokens` per request |
| `SIM_INJECT_ERROR_RATE` | `float` | `0.0` | `[0.0, 1.0]` | Chaos hook: probability of immediate HTTP `500` OpenAI error |
| `SIM_INJECT_EXTRA_PREFILL_MS` | `float` | `0.0` | finite, `>= 0` | Chaos hook: constant extra prefill latency (ms) added to every request |
| `SIM_INJECT_KV_PRESSURE_BLOCKS` | `int` | `0` | `>= 0` | Chaos hook: permanently pinned synthetic KV blocks (clamped to `total_kv_blocks`) |

---

## 8. Chaos Injection Recipes

All chaos knobs default to `0` (disabled) and are **never** present in real GPU `vllm/vllm-openai` deployments (`gpu-prod`). Use them in unit tests or `local-kind` drills to deterministically exercise failure handling:

- **Circuit-breaker & retry drill:** Set `SIM_INJECT_ERROR_RATE=1.0` on one replica to trip the Go router's `3`-failure circuit breaker in seconds and verify seamless pre-first-byte failover to healthy siblings.
- **Saturation shedding & KEDA scale-out drill:** Set `SIM_TOTAL_KV_BLOCKS=256` and `SIM_INJECT_KV_PRESSURE_BLOCKS=240` (`usage_ratio = 0.9375`). Even with zero traffic, the replica immediately exposes `vllm:kv_cache_usage_perc = 0.9375` — exercising `ApplyKVPressure` (`>= 0.85`), quadratic saturation shedding (`> 0.90`), KEDA scale-out (`> 0.792` fleet avg), and rapid `PreemptionRequired` cascades.
- **Slow-replica tail-TTFT & timeout drill:** Set `SIM_INJECT_EXTRA_PREFILL_MS=2500` to validate TTFT alerting rules and `proxy.response_header_timeout` `504` behavior.

---

## 9. Explicit Fidelity Boundaries vs. Real GPU vLLM

The simulator is a **mechanistic analytical model**, not a CUDA kernel emulator. It intentionally does **not** model:

1. **Real BPE tokenization boundaries:** Byte-block chunking (`64` bytes $\approx$ `16` tokens) approximates English/code BPE density closely but does not reproduce script-specific tokenization ratios (e.g., dense CJK/Thai multibyte encodings) or special chat-template control tokens.
2. **Chunked-prefill / decode SM interference:** Real GPU continuous batching shares streaming multiprocessors (SMs) and GDDR6/HBM memory bandwidth between concurrent prefill chunks and decode steps; here prefill and decode contention are modeled separately.
3. **CUDA VRAM fragmentation, host-swap latency, and hardware failures:** Does not emulate CUDA allocator fragmentation, PCIe CPU-offload swap overhead, or NVIDIA DCGM hardware telemetry (`DCGM_FI_DEV_GPU_UTIL`, VRAM temperature, power throttling, XID errors).

Because of these boundaries, InferGrid explicitly pairs **continuous algorithmic/control-plane verification** on `simulator/` (unit tests, CI, `local-kind`) with **real hardware performance validation** on GCP NVIDIA L4 GPUs running upstream `vllm/vllm-openai` + `dcgm-exporter` (`ADR-005`).

---

## 10. Local Development, Testing & Container Build

### Run Tests and Linter

```bash
cd simulator
uv sync --all-extras
uv run pytest -v
uv run ruff check src tests
```

### Run Locally and Smoke-Test

```bash
cd simulator
SIM_REPLICA_ID=sim-0 SIM_PORT=8000 uv run infergrid-sim
```

In a second terminal:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models
curl -N -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct-AWQ","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"Explain PagedAttention prefix caching."}]}'
curl -s http://127.0.0.1:8000/metrics | grep '^vllm:'
```

### Build Container Image

```bash
docker build -t infergrid-simulator:local simulator/
# or with Podman:
podman build -t infergrid-simulator:local simulator/
```
