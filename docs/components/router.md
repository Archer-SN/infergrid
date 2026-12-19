# InferGrid Control-Plane Router (`router/`)

The InferGrid router (`infergrid-router`) is a single-binary Go 1.24 control-plane reverse proxy purpose-built for stateful LLM inference fleets running vLLM (or the faithful InferGrid vLLM simulator). It replaces blind Layer-4/Layer-7 load balancers with **prefix-locality-aware, GPU KV-cache-pressure-aware, unbuffered SSE routing** — without modifying upstream vLLM internals.

For high-level system architecture and cross-cutting decisions, see [docs/architecture.md](../architecture.md), [ADR-001](../adr/ADR-001-go-router-python-bench-sim.md), and [ADR-002](../adr/ADR-002-radix-lru-kv-scoring.md).

---

## 1. Package Architecture & Dependency Graph

The router is structured as seven cohesive `internal/` packages plus one thin `cmd/infergrid-router` entrypoint. Dependencies form a strict directed acyclic graph (DAG) with narrow interfaces (`discovery.Provider`, `metrics.Store`), keeping every package independently testable under `go test -race` without spinning up Kubernetes or external collectors.

```mermaid
flowchart TD
    Main["cmd/infergrid-router\n(CLI, topology sync, graceful drain)"]
    Proxy["internal/proxy\n(SSE proxy, circuit breaker, probes)"]
    Sched["internal/scheduler\n(RR, least-queue, prefix-kv-aware)"]
    Metrics["internal/metrics\n(500ms /metrics scraper + parser)"]
    Prefix["internal/prefix\n(64B FNV-1a chunker + trie/LRU)"]
    Disc["internal/discovery\n(Static & K8s EndpointSlice)"]
    Tel["internal/telemetry\n(Prometheus registry + OTel SDK)"]
    Cfg["internal/config\n(YAML + env loader + validator)"]

    Main --> Cfg
    Main --> Disc
    Main --> Metrics
    Main --> Prefix
    Main --> Sched
    Main --> Proxy
    Main --> Tel

    Proxy --> Cfg
    Proxy --> Disc
    Proxy --> Prefix
    Proxy --> Sched
    Proxy --> Tel

    Sched --> Cfg
    Sched --> Disc
    Sched --> Metrics
    Sched --> Prefix

    Metrics --> Cfg
    Metrics --> Disc

    Prefix --> Cfg
    Tel --> Cfg
```

### Topology Cleanup & Lifecycle Wiring (`cmd/infergrid-router`)

`cmd/infergrid-router/main.go` owns the process lifecycle and a background topology reconciliation loop subscribed to `discovery.Provider.Subscribe()`. Whenever Kubernetes scales vLLM replicas up or down (for example via KEDA or rolling upgrades):

1. **Added replicas** start a dedicated `metrics.Scraper` polling goroutine and initialize Prometheus gauges (`infergrid_router_backend_inflight = 0`, `infergrid_router_circuit_breaker_state = 0`) so dashboards show healthy idle pods immediately.
2. **Retired replicas** are purged atomically across every stateful component:
   - `metrics.Scraper.SetEndpoints(eps)` cancels the pod's polling goroutine and deletes its metrics snapshot.
   - `prefix.Tracker.RemoveReplica(id)` strips all trie memberships, prunes empty trie branches upward, and frees the replica's LRU.
   - `scheduler.RemoveReplica(id)` removes the pod's map entry while any draining `Decision` safely decrements its captured `*atomic.Int64` pointer without resurrecting the map entry.
   - `proxy.Breaker.RemoveReplica(id)` releases the pod's circuit-breaker state.
   - `telemetry.RemoveReplicaMetrics(id)` deletes per-replica Prometheus gauge series so retired pod names never leak cardinality.
3. **Graceful shutdown (`SIGINT`/`SIGTERM`):** Immediately calls `handler.SetDraining(true)` (flipping `/healthz` and `/readyz` to `503`), drains active SSE streams via `proxySrv.Shutdown(shutdownCtx)` up to `shutdown_timeout` (default `30s`), shuts down the metrics server, closes idle upstream connections, cancels discovery/topology loops, stops all scrape goroutines (`scraper.Close()`), and flushes OpenTelemetry trace batches (`tel.Shutdown(shutdownCtx)`).

---

## 2. Package-by-Package Design Rationale

### `internal/config` — Typed Configuration & Fail-Fast Validation

- **Why fail fast at startup:** Misconfigured weights (e.g., `NaN`, negative penalties, `scrape.timeout > scrape.interval`, or `kv_saturation_threshold >= 1.0`) produce silent routing pathologies under load. `Config.Validate()` enforces all mathematical and operational invariants before any listener binds.
- **Layering precedence:** `Default()` $\rightarrow$ optional YAML file (`-config`) $\rightarrow$ `INFERGRID_*` / `OTEL_EXPORTER_OTLP_ENDPOINT` environment overrides $\rightarrow$ `Validate()`. This lets one immutable Kubernetes `ConfigMap` base work cleanly across `local-kind` and `gpu-prod` overlays with targeted env overrides.

### `internal/discovery` — Static & Kubernetes EndpointSlice Discovery

- **Why headless-Service `EndpointSlice` instead of a `ClusterIP` Service:** Routing through `kube-proxy` strips pod identity and scatters shared-prefix requests randomly across replicas, destroying Automatic Prefix Caching (APC) hit rates and making per-pod `/metrics` scraping impossible. Watching `discovery.k8s.io/v1` `EndpointSlice` objects labeled `kubernetes.io/service-name=<service>` gives the router direct pod IPs and stable pod-name IDs with namespace-scoped RBAC (`get/list/watch` on `endpointslices` only).
- **Strict readiness gating:** `isEndpointReady` admits an endpoint **only** when `Ready != nil && *Ready == true`, `Serving != false`, and `Terminating != true`. Excluding `Ready == nil` and `Terminating == true` ensures cold-starting pods (loading 5+ GB weights) and draining Spot-preempted pods receive zero new traffic.
- **Lock-ordered snapshot coalescing:** Updates write to a buffered channel of size `1` (draining any unread stale snapshot first), so a busy consumer always receives the latest topology without blocking `client-go` informer callbacks.
- **Static parity:** `StaticProvider` exposes the exact same `Provider` interface for zero-Kubernetes local development, simulator testing, and deterministic unit tests.

### `internal/metrics` — Live vLLM Prometheus Scraper & Staleness Tracking

- **Why one goroutine per replica + `expfmt`:** Polling `GET <pod>/metrics` every `500ms` with a strict `400ms` request timeout isolates slow or wedged pods from each other. Decoding with `github.com/prometheus/common/expfmt` (`model.UTF8Validation`) handles arbitrary Prometheus label sets, scientific notation, and multi-series sums cleanly without fragile regex parsing.
- **vLLM V1/V0 metric compatibility:** `ParseVLLMMetrics` prefers vLLM V1 (v0.8+) metric `vllm:kv_cache_usage_perc` and automatically falls back to V0 alias `vllm:gpu_cache_usage_perc`, clamping utilization to `[0.0, 1.0]`. It also parses `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:prefix_cache_hits_total`, and `vllm:prefix_cache_queries_total`.
- **Staleness & worker identity guards:** After `stale_threshold` (default `3`, i.e., `1.5s`) consecutive scrape failures, `Snapshot.Stale` flips to `true` so the scheduler penalizes unobservable replicas rather than trusting frozen optimistic numbers. Each worker checks pointer identity (`s.workers[id] == worker`) under lock before recording results, preventing a cancelled goroutine from resurrecting a deleted pod's snapshot.
- **Closed-loop KV eviction feedback:** On every successful scrape, `Scraper.OnUpdate` runs *outside* internal locks and calls `prefix.Tracker.ApplyKVPressure(replicaID, snap.Metrics.KVCacheUsage)`.

### `internal/prefix` — 64-Byte Chained FNV-1a Chunker & Shadow KV Trie/LRU

- **Why byte-block chunking without an embedded tokenizer:** Embedding a model-specific BPE tokenizer (Rust/CGO bindings + HuggingFace vocab files) in the Go hot path couples the router to one model family and breaks static `CGO_ENABLED=0` distroless builds. English and code BPE tokenizers average ~4 bytes/token, so `block_size_bytes: 64` closely approximates vLLM's 16-token PagedAttention APC block boundary in pure Go stdlib at microsecond latency.
- **Why causal chained FNV-1a hashing:**
  $$h(0) = \text{FNV1a}_{64}(\text{block}_0), \qquad h(i) = \text{FNV1a}_{64}\!\left(\text{uint64LE}(h(i-1)) \;\|\; \text{block}_i\right)$$
  In causal self-attention, block $i$'s KV tensors depend on every preceding token in blocks $0 \dots i-1$. Chaining $h(i-1)$ into $h(i)$ mirrors vLLM's own APC block hashing: two requests with identical trailing text but different system prompts never false-match.
- **Why verbatim body preservation:** `ExtractAndChunk` reads at most `max_prefix_bytes` (`64 KiB`) into a temporary canonical buffer (`model` + `messages`/`prompt`) without ever modifying the raw HTTP body slice. Forwarding the untouched original bytes preserves all vLLM/OpenAI extensions (`tools`, `guided_json`, `response_format`, `repetition_penalty`) and avoids JSON re-marshaling overhead.
- **Why leaf-to-root LRU touch order:** `Tracker.Record` touches trie nodes from deepest leaf back to root, keeping every ancestor block strictly closer to the LRU front than its descendants. Evictions from the LRU tail therefore always discard suffix blocks before shared system-prompt ancestors, preserving contiguous cached prefixes.
- **Why idempotent dynamic-capacity pressure clamping:** When live vLLM KV utilization $u \ge \text{eviction\_pressure\_threshold}$ (`0.85`), `ApplyKVPressure` computes an absolute target size:
  $$\text{target} = \left\lfloor \max\!\left(0.10,\; 1.0 - (u - (\theta_{\text{evict}} - 0.05))\right) \cdot \text{MaxBlocksPerReplica} \right\rfloor$$
  and evicts oldest blocks **only while** $\text{len}(\text{lru}) > \text{target}$. Clamping to an absolute target rather than evicting a percentage on every poll avoids geometric cache drain across repeated `500ms` scrapes while keeping the shadow model aligned with real GPU VRAM eviction. Empty leaf nodes prune upward immediately, bounding trie memory strictly at $O(R \times \text{MaxBlocksPerReplica})$.

### `internal/scheduler` — Multi-Policy Composite Scoring & Anti-Herding

Supports three runtime-selectable policies via `X-InferGrid-Policy` (or `default_policy`):

1. **`round-robin`:** Lock-free `atomic.Uint64` rotation across healthy candidates (baseline control policy).
2. **`least-queue`:** Minimizes $\text{EffectiveQueue}(r) = \text{Running}(r) + \text{Waiting}(r) + \text{LocalInFlight}(r)$ with unclamped negative score $-\text{EffectiveQueue}(r) / Q_{\text{norm}} - \text{Penalty}_{\text{stale}}(r)$.
3. **`prefix-kv-aware`:** Balances prefix reuse against GPU VRAM saturation and queueing:
   $$\text{Score}(r) = w_p \cdot \text{PrefixMatchRatio}(r) - w_k \cdot \text{KVCacheUtil}(r) - w_q \cdot \min\!\left(1.0, \frac{\text{EffectiveQueue}(r)}{Q_{\text{norm}}}\right) - \text{Penalty}_{\text{sat}}(r) - \text{Penalty}_{\text{stale}}(r)$$
   where for $\text{KVCacheUtil}(r) > \theta_{\text{sat}}$ (`0.90`):
   $$\text{Penalty}_{\text{sat}}(r) = \alpha_{\text{sat}} \cdot \left(\frac{\text{KVCacheUtil}(r) - \theta_{\text{sat}}}{1.0 - \theta_{\text{sat}}}\right)^2$$

- **Why quadratic saturation shedding:** A linear penalty either penalizes healthy `0.85` utilization too early or fails to override $w_p = 1.0$ at `0.97+`; a hard cutoff causes flapping around `0.90`. The smooth quadratic barrier is zero at `0.90`, rises gently to `0.50` at `0.95`, and exceeds `1.0` near `0.971` — forcing memory safety to override even a 100% prefix hit before vLLM triggers sequence preemptions.
- **Why synchronous `LocalInFlight` accounting:** Between `500ms` metrics scrapes, a sudden burst of requests would all see stale `Running=0, Waiting=0` and herd onto one GPU. `Select()` increments an atomic per-replica counter synchronously before returning a `Decision` whose `sync.Once`-guarded `Release()` decrements it upon stream completion.
- **Why exact-subset tie-breaking (`pickWinner`):** Among candidates within `1e-9` of `bestScore`, `pickWinner` keeps only those achieving minimum `localInFlight` and rotates `tieBreaker` modulo `len(ties)` — guaranteeing an exact $1/k$ uniform split even on partial ties (e.g., 2 tied out of 5 replicas) rather than positional index skew.

### `internal/proxy` — Unbuffered SSE Reverse Proxy & Per-Replica Circuit Breaker

- **Why `bufio.Reader.ReadBytes('\n')` instead of `bufio.Scanner`:** `bufio.Scanner` defaults to a 64 KiB line limit and fails with `bufio.ErrTooLong` on large SSE deltas (such as structured JSON tool calls or logprobs). `bufio.Reader.ReadBytes('\n')` streams arbitrarily long SSE lines verbatim and flushes immediately (`http.Flusher`) after every line/chunk with zero artificial buffering.
- **Why NO `http.Client.Timeout` and NO `http.Server.WriteTimeout`:** A total request or write timeout aborts healthy long-running token generations mid-stream. Instead, `http.Transport.ResponseHeaderTimeout` (`120s`) bounds upstream prefill/header stalls (returning `504 Gateway Timeout`), `DialTimeout` (`3s`) bounds TCP connects, and `ReadHeaderTimeout` (`10s`) protects against slowloris ingress — while active SSE streams run freely until completion or client disconnect.
- **Why `DisableCompression: true`:** Prevents Go's `http.Transport` from injecting `Accept-Encoding: gzip` and buffering/mutating upstream chunk boundaries.
- **Passive TTFT & TPOT telemetry:** Without delaying flushes, `streamSSE` inspects `data: {...}` lines for non-empty `choices[0].delta.content` (chat completions) or `choices[0].text` (completions). On the first non-empty token it records `TTFT` and adds OTel event `first_token_received`; upon clean completion with `tokenCount >= 2`, it computes approximate $\text{TPOT} = (\text{E2E} - \text{TTFT}) / (\text{tokenCount} - 1)$ and records both Prometheus histograms and OTel span attributes.
- **Why `IsAvailable` (read-only) is separate from `Allow` (state-mutating):** If `/readyz` or multi-candidate pre-filtering called `Allow`, every expired `Open` replica would transition to `HalfOpen` with `probeInFlight = true` — stranding unchosen replicas permanently locked in `HalfOpen`. The handler therefore pre-filters with read-only `IsAvailable`, lets `scheduler.Select` choose one winner, and atomically claims `Allow` on the winner only (retrying selection seamlessly if another goroutine raced for the single probe). `CancelProbe` releases the probe slot if the downstream client disconnects before observing an upstream result.

### `internal/telemetry` — Isolated Prometheus Registry & OpenTelemetry Tracing

- **Dedicated Prometheus registry:** Registers all eight `infergrid_router_*` metrics on an isolated `prometheus.NewRegistry()` (never `prometheus.DefaultRegisterer`) and caches `promhttp.HandlerFor` once in `telemetry.New()`, preventing test cross-contamination and per-scrape allocations.
- **Zero-overhead tracing when disabled:** When `telemetry.otlp_endpoint` (`OTEL_EXPORTER_OTLP_ENDPOINT`) is empty, installs `noop.NewTracerProvider()` with zero network sockets or background goroutines. When configured, exports batched spans over OTLP/gRPC and propagates standard W3C `traceparent`/`baggage` headers upstream.

---

## 3. Configuration Reference

`infergrid-router` loads built-in defaults, overlays an optional YAML file passed via `-config <path>`, overlays environment variables, and validates every invariant before startup.

### Complete YAML Configuration (with Defaults)

```yaml
listen_addr: ":8080"
metrics_addr: ":9090"
default_policy: "prefix-kv-aware" # round-robin | least-queue | prefix-kv-aware
shutdown_timeout: 30s

discovery:
  mode: "static" # static | k8s
  static_endpoints: # required when mode=static
    - "http://127.0.0.1:8001"
    - "http://127.0.0.1:8002"
  k8s_namespace: "infergrid" # required when mode=k8s
  k8s_service_name: "vllm-headless" # required when mode=k8s
  k8s_target_port: 8000 # fallback port if EndpointSlice omits port

scrape:
  interval: 500ms # must be > 0 and >= timeout
  timeout: 400ms # must be > 0 and <= interval
  stale_threshold: 3 # consecutive failed scrapes before Stale=true (>= 1)

prefix:
  block_size_bytes: 64 # >= 8 (~16 BPE tokens)
  max_prefix_bytes: 65536 # >= block_size_bytes (64 KiB cap)
  max_blocks_per_replica: 4096 # >= 16 (use ~16384 on 24 GB NVIDIA L4)
  eviction_pressure_threshold: 0.85 # in (0, 1); clamps shadow LRU on high KV usage

scoring:
  prefix_weight: 1.0 # finite >= 0 (w_p)
  kv_weight: 0.65 # finite >= 0 (w_k)
  queue_weight: 0.50 # finite >= 0 (w_q)
  queue_norm: 16.0 # finite > 0 (Q_norm)
  kv_saturation_threshold: 0.90 # in (0, 1) (theta_sat)
  saturation_penalty: 2.0 # finite >= 0 (alpha_sat quadratic coefficient)
  stale_penalty: 0.75 # finite >= 0

proxy:
  response_header_timeout: 120s # > 0; bounds prefill/header stall without cutting SSE
  dial_timeout: 3s # > 0; TCP dial & TLS handshake bound
  circuit_failure_threshold: 3 # >= 1 consecutive failures to open circuit
  circuit_base_backoff: 2s # > 0; initial Open duration
  circuit_max_backoff: 30s # >= circuit_base_backoff; exponential cap
  max_body_bytes: 4194304 # > 0; 4 MiB request payload limit

telemetry:
  service_name: "infergrid-router"
  otlp_endpoint: "" # e.g. "otel-collector:4317"; empty disables OTLP export
  otlp_insecure: true # applies to bare host:port OTLP endpoints
```

### Environment Variable Overrides

Every supported environment variable overrides both built-in defaults and YAML file values:

| Environment Variable | Target Config Field | Default | Notes |
|---|---|---|---|
| `INFERGRID_LISTEN_ADDR` | `listen_addr` | `:8080` | Proxy listener address (`host:port`) |
| `INFERGRID_METRICS_ADDR` | `metrics_addr` | `:9090` | Dedicated Prometheus `/metrics` listener address |
| `INFERGRID_DEFAULT_POLICY` | `default_policy` | `prefix-kv-aware` | One of `round-robin`, `least-queue`, `prefix-kv-aware` |
| `INFERGRID_DISCOVERY_MODE` | `discovery.mode` | `static` | `static` or `k8s` |
| `INFERGRID_STATIC_ENDPOINTS` | `discovery.static_endpoints` | `[]` | Comma-separated backend base URLs (whitespace trimmed) |
| `INFERGRID_K8S_NAMESPACE` | `discovery.k8s_namespace` | `infergrid` | Namespace for `EndpointSlice` SharedInformer |
| `INFERGRID_K8S_SERVICE` | `discovery.k8s_service_name` | `vllm-headless` | Label value for `kubernetes.io/service-name` |
| `INFERGRID_K8S_TARGET_PORT` | `discovery.k8s_target_port` | `8000` | Integer port in `1..65535` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `telemetry.otlp_endpoint` | `""` | OTLP/gRPC collector endpoint (`host:port`, `http://...`, or `https://...`) |

---

## 4. HTTP API, Headers & Observability

### Endpoints

| Port | Method & Path | Behavior |
|---|---|---|
| `:8080` | `POST /v1/chat/completions` | Policy-routed OpenAI chat completions proxy (streaming SSE & non-streaming JSON) |
| `:8080` | `POST /v1/completions` | Policy-routed OpenAI text completions proxy (streaming SSE & non-streaming JSON) |
| `:8080` | `GET /v1/models` | Proxies to first healthy non-circuit-broken backend (1 pre-first-byte retry; `503` if none) |
| `:8080` | `GET, HEAD /healthz` | Liveness probe: `200 OK` normally, `503 Service Unavailable` once graceful shutdown draining begins |
| `:8080` | `GET, HEAD /readyz` | Readiness probe: `200 OK` iff not draining **and** $\ge 1$ discovered endpoint is currently available (`IsAvailable == true`); `503` otherwise |
| `:9090` | `GET /metrics` | Isolated Prometheus text exposition for all `infergrid_router_*` metrics |

### Custom Control & Observability Headers

| Header | Direction | Format / Values | Purpose |
|---|---|---|---|
| `X-InferGrid-Policy` | Request & Response | `round-robin` \| `least-queue` \| `prefix-kv-aware` | Per-request policy override for A/B/C benchmarking on a live cluster; invalid values fail fast with `400 Bad Request`. Echoed on responses. |
| `X-InferGrid-Replica` | Response | Replica ID (pod name or `host:port`) | Identifies the winning vLLM replica for `curl -i` inspection and benchmark attribution. |
| `X-InferGrid-Prefix-Match` | Response | `0.000` – `1.000` (`%.3f`) | Winning replica's predicted longest contiguous prefix match ratio from `prefix.Tracker`. |
| `Cache-Control` / `X-Accel-Buffering` | Response (SSE) | `no-cache` / `no` | Instructs downstream proxies and ingress controllers (e.g., NGINX/Envoy) not to buffer SSE chunks. |
| `traceparent` / `baggage` | Request & Upstream | W3C Trace Context | Extracted from incoming requests and injected upstream when OpenTelemetry tracing is active. |

### OpenAI-Compatible Error Responses

All router-generated errors return `Content-Type: application/json` in standard OpenAI envelope format:

```json
{
  "error": {
    "message": "invalid X-InferGrid-Policy \"bogus\"; valid values: round-robin, least-queue, prefix-kv-aware",
    "type": "invalid_request_error"
  }
}
```

| HTTP Status | `error.type` | Trigger |
|---|---|---|
| `400 Bad Request` | `invalid_request_error` | Unrecognized `X-InferGrid-Policy` header or unreadable request body |
| `404 Not Found` | `invalid_request_error` | Unrecognized route path |
| `405 Method Not Allowed` | `invalid_request_error` | Wrong HTTP verb for a known route (includes `Allow` header) |
| `413 Request Entity Too Large` | `invalid_request_error` | Request body exceeds `proxy.max_body_bytes` |
| `502 Bad Gateway` | `server_error` | Upstream connection/dial failure after pre-first-byte retry exhausted |
| `503 Service Unavailable` | `server_error` | Zero healthy/available replicas or upstream `503` after retry exhausted |
| `504 Gateway Timeout` | `timeout_error` | Upstream `ResponseHeaderTimeout` exceeded (or client request deadline exceeded) |

### Prometheus Metrics (`:9090/metrics`)

| Metric Name | Type | Labels | Meaning |
|---|---|---|---|
| `infergrid_router_requests_total` | Counter | `policy`, `replica`, `status_code` | Total inference requests handled by policy, target replica, and HTTP status |
| `infergrid_router_routing_decision_seconds` | Histogram | `policy` | Time spent filtering candidates, querying the prefix trie, and scoring replicas |
| `infergrid_router_predicted_prefix_match_ratio` | Histogram | `policy` | Predicted prefix match ratio (`0.0`..`1.0` in `0.1` buckets) for winning replicas |
| `infergrid_router_ttft_seconds` | Histogram | `policy`, `replica` | Time-to-first-token observed on streaming `2xx` SSE responses |
| `infergrid_router_tpot_seconds` | Histogram | `policy`, `replica` | Approximate time-per-output-token across streamed chunks (`tokenCount >= 2`) |
| `infergrid_router_e2e_latency_seconds` | Histogram | `policy`, `replica` | Full request duration from ingress to final response byte |
| `infergrid_router_backend_inflight` | Gauge | `replica` | Router's synchronous local in-flight request count per replica |
| `infergrid_router_circuit_breaker_state` | Gauge | `replica` | Circuit breaker state per replica (`0=closed`, `1=open`, `2=half-open`) |

### OpenTelemetry Span Hierarchy

```text
infergrid.request (SpanKindServer: http.method, http.target, infergrid.policy, infergrid.prefix_blocks)
├── infergrid.route (infergrid.policy, infergrid.candidates, infergrid.replica, infergrid.score, infergrid.predicted_prefix_ratio)
└── infergrid.upstream_stream (SpanKindClient: infergrid.replica, infergrid.policy, infergrid.attempt, http.status_code, infergrid.sse)
    ├── Event: first_token_received (infergrid.ttft_ms)
    └── Attributes on SSE completion: infergrid.tpot_ms, infergrid.output_tokens
```

---

## 5. Circuit Breaker State Machine & Retry Safety Guarantees

Each discovered replica maintains an independent circuit breaker (`internal/proxy/breaker.go`) with configurable `failureThreshold` (default `3`), `baseBackoff` (`2s`), and `maxBackoff` (`30s`).

```mermaid
stateDiagram-v2
    [*] --> Closed

    Closed --> Closed: "RecordSuccess (reset failures=0)\nor failures < threshold"
    Closed --> Open: "RecordFailure and\nfailures >= threshold\n[backoff = baseBackoff, exp = 1]"

    Open --> Open: "now < openUntil\n(Allow returns false)"
    Open --> HalfOpen: "now >= openUntil and Allow()\n[probeInFlight = true, 1 probe only]"

    HalfOpen --> HalfOpen: "Concurrent Allow() returns false;\nCancelProbe() frees probe slot"
    HalfOpen --> Closed: "RecordSuccess\n(reset failures=0, exp=0)"
    HalfOpen --> Open: "RecordFailure\n[backoff = min(base * 2^exp, maxBackoff), exp++]"
```

### Backoff Progression

With defaults (`circuit_base_backoff: 2s`, `circuit_max_backoff: 30s`), repeated open/probe failures back off as:

$$2\text{s} \;\rightarrow\; 4\text{s} \;\rightarrow\; 8\text{s} \;\rightarrow\; 16\text{s} \;\rightarrow\; 30\text{s} \;\rightarrow\; 30\text{s}\dots$$

Upon the first successful half-open probe (`RecordSuccess`), both consecutive failures and the backoff exponent reset to `0`. While already `Open`, straggler failures from previously dispatched concurrent requests do not prematurely advance the exponent before a half-open probe is actually attempted.

### Safe Retry Boundary

LLM token generation is stateful and non-idempotent once output tokens reach the client. The proxy enforces a strict **pre-first-byte retry invariant**:

| Failure Scenario | Downstream Bytes Written? | Breaker Action | Router Behavior |
|---|---|---|---|
| TCP dial error / connection drop before headers | No | `RecordFailure(r)` | **Retry once** on next highest-scoring healthy replica (excluding failed replica); `502`/`504` if exhausted |
| Upstream HTTP `502` or `503` | No | `RecordFailure(r)` | **Retry once** on next healthy replica; `502`/`503` if exhausted |
| Upstream `ResponseHeaderTimeout` (`120s`) | No | `RecordFailure(r)` | **No retry**; fail deterministically with `504 Gateway Timeout` |
| Upstream HTTP `500` (non-502/503 `5xx`) | No (forwarded as-is) | `RecordFailure(r)` | **No retry**; forward upstream status/body, skip prefix trie update |
| Upstream HTTP `4xx` (invalid prompt/model) | No (forwarded as-is) | `RecordSuccess(r)` | **No retry**; forward upstream status/body, do not trip breaker or warm prefix trie |
| Mid-stream SSE disconnect after headers/chunks flushed | **Yes** | `RecordFailure(r)` | **Never retry** (prevents duplicated/corrupted tokens); close stream cleanly and release `InFlight` |
| Downstream client disconnects mid-request | Maybe | `CancelProbe(r)` (pre-response) or `RecordSuccess(r)` (healthy 2xx stream) | Release `InFlight` and half-open probe slot cleanly without penalizing healthy backends |

---

## 6. Container Image (`router/Dockerfile`)

`router/Dockerfile` uses a reproducible two-stage build:

1. **Builder (`golang:1.24-bookworm`):** Downloads modules first (`COPY go.mod go.sum` + `go mod download`) for layer caching, then compiles a stripped static binary (`CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w"`).
2. **Runtime (`gcr.io/distroless/static-debian12:nonroot`):** Contains only CA certificates, timezone data, and `/infergrid-router` running as `nonroot:nonroot` with no shell or package manager — exposing ports `8080` (inference proxy) and `9090` (Prometheus `/metrics`), compatible with Kubernetes `readOnlyRootFilesystem: true`.

Build locally with Docker or Podman:

```bash
docker build -t infergrid-router:local ./router
```

---

## 7. Local Quickstart & Verification

### Run Tests, Race Detector, Linting & Build

```bash
cd router
gofmt -l .
go vet ./...
go test -race -count=3 -cover ./...
go build -o /tmp/infergrid-router ./cmd/infergrid-router && rm /tmp/infergrid-router
```

### Run Locally Against Static Backends

With two or more vLLM (or InferGrid simulator) instances running on `:8001` and `:8002`:

```bash
cd router
INFERGRID_DISCOVERY_MODE=static \
INFERGRID_STATIC_ENDPOINTS="http://127.0.0.1:8001,http://127.0.0.1:8002" \
INFERGRID_DEFAULT_POLICY=prefix-kv-aware \
go run ./cmd/infergrid-router
```

Inspect routing headers, streaming behavior, health probes, and Prometheus metrics:

```bash
# Check liveness & readiness
curl -s http://127.0.0.1:8080/healthz
curl -s http://127.0.0.1:8080/readyz

# Send a streaming request with explicit policy header and inspect X-InferGrid-* headers
curl -iN http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-InferGrid-Policy: prefix-kv-aware" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "stream": true,
    "messages": [
      {"role": "system", "content": "You are a systems engineering assistant."},
      {"role": "user", "content": "Explain PagedAttention KV block sharing."}
    ]
  }'

# Scrape router Prometheus metrics
curl -s http://127.0.0.1:9090/metrics | grep '^infergrid_router_'
```
