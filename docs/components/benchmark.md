# InferGrid Async Benchmarking, SLO Goodput & Pareto Suite (`benchmark/`)

The InferGrid benchmarking suite (`infergrid-bench`) is an asynchronous Python (`httpx`, `asyncio`, `pydantic`, `matplotlib`, `rich`) load generator, SLO goodput analyzer, and headless Pareto plotter designed to quantitatively evaluate LLM routing policies (`round-robin`, `least-queue`, `prefix-kv-aware`) and KEDA autoscaling behavior on identical workloads — both locally against `infergrid-sim` and on real NVIDIA L4 GPUs running `vllm/vllm-openai`.

For system-wide context and the rationale behind separating the Go control-plane router from the Python benchmarking stack, see [docs/architecture.md](../architecture.md), [ADR-001](../adr/ADR-001-go-router-python-bench-sim.md), and [ADR-002](../adr/ADR-002-radix-lru-kv-scoring.md).

---

## 1. Why LLM Inference Benchmarking Requires SLO Goodput

In traditional stateless web services, raw requests per second (RPS) at a fixed concurrency often serves as a reasonable throughput proxy. In LLM inference serving, **raw throughput (`tokens/sec` or `RPS`) is actively misleading** without per-request tail-latency SLO constraints:

1. **Continuous batching rewards queueing on raw throughput:** Packing large batches increases GPU tensor-core utilization and aggregate output tokens/sec, *but* pushes waiting-queue latency and prefill stalls past interactive user tolerances. A saturated cluster can report peak `tok/s` while delivering 3–5 second TTFT freezes to end users.
2. **Prefix cache thrashing hides behind mean latency:** Under `round-robin` across $N$ replicas, cold misses ($1 - 1/N$ of traffic) spike tail TTFT (p95/p99) even when mean TTFT looks acceptable at low load. As concurrency climbs, redundant prefill compute consumes GPU SMs and KV-cache headroom, starving concurrent decode steps.
3. **Errors must penalize capacity:** Counting fast HTTP `500`/`503` failures toward throughput or excluding them from the SLO denominator makes a crashing cluster appear artificially fast.

InferGrid therefore treats **SLO Goodput** — the fraction and absolute rate of total requests that succeed *and* simultaneously satisfy interactive TTFT and TPOT bounds — as the primary production capacity metric.

---

## 2. Mathematical Metric Definitions (`stats.py`)

For each request $i \in \{1, \dots, N\}$ sent via `POST /v1/chat/completions` (`stream: true`), the runner records monotonic `time.perf_counter()` timestamps:

- $t_{\text{start},i}$: immediately before issuing the HTTP request.
- $t_{\text{first},i}$: arrival of the first SSE chunk containing a non-empty `choices[0].delta.content` (or `choices[0].text`) string. Empty role-announcement frames (`delta: {"role": "assistant", "content": ""}`) are explicitly skipped so TTFT measures real token generation.
- $t_{\text{end},i}$: arrival of `data: [DONE]` (or stream EOF if the upstream closes cleanly after `finish_reason: "stop"`).
- $K_i$: count of non-empty streamed content chunks (`output_tokens`).

### Per-Request Latency Metrics

$$\text{TTFT}_i = \max\!\left(0,\; (t_{\text{first},i} - t_{\text{start},i}) \times 1000\right)\;\text{[ms]}$$

$$\text{E2E}_i = \max\!\left(\text{TTFT}_i,\; (t_{\text{end},i} - t_{\text{start},i}) \times 1000\right)\;\text{[ms]}$$

$$\text{TPOT}_i = \begin{cases} \dfrac{\text{E2E}_i - \text{TTFT}_i}{K_i - 1} & \text{if } K_i \ge 2 \\[8pt] 0.0 & \text{if } K_i = 1 \end{cases}\;\text{[ms/token]}$$

> **Why divide by $K_i - 1$?** The first output token is produced at the end of prefill (`t_first`), so generating $K_i$ output tokens requires exactly $K_i - 1$ inter-token decode intervals after TTFT. Dividing by $K_i$ would under-report inter-token latency (ITL) on short responses. A 200 OK SSE stream that emits $K_i = 0$ content tokens is marked `ok=False` (`empty SSE stream (0 output tokens)`) rather than treated as a fast success.

### Aggregate Throughput & Linear-Interpolation Percentiles

Let $S = \{i : \text{ok}_i = \text{True}\}$ be the set of successful requests and $D > 0$ be the measured wall-clock sweep duration in seconds:

$$\text{ErrorRate} = \frac{N - |S|}{N}, \qquad \text{Throughput}_{\text{rps}} = \frac{|S|}{D}, \qquad \text{OutputTokSec} = \frac{\sum_{i \in S} K_i}{D}$$

Latency quantiles (p50, p95, p99 for TTFT, TPOT, and E2E) are computed over successful requests using **exact linear interpolation** matching NumPy's default `method="linear"` (implemented in pure Python with zero extra numeric dependency in `stats.py`):

$$p_q(x) = x_{\lfloor idx \rfloor} + \left(idx - \lfloor idx \rfloor\right)\left(x_{\lceil idx \rceil} - x_{\lfloor idx \rfloor}\right), \qquad idx = \frac{q}{100}(n - 1)$$

where $x_0 \le x_1 \le \dots \le x_{n-1}$ are the sorted finite observations. The exact same `percentile()` function is shared by `stats.py` and `plots.py` so reported p99 values in `summary.json`, `report.md`, and `ttft_cdf_comparison.png` never disagree.

### SLO Goodput

A request $i$ satisfies the interactive SLO $(L_{\text{ttft}}, L_{\text{tpot}})$ (defaults: `500 ms` TTFT and `50 ms` TPOT) iff:

$$\text{MeetsSLO}(i) \iff \text{ok}_i \;\land\; (\text{TTFT}_i \ne \text{None}) \;\land\; (\text{TTFT}_i \le L_{\text{ttft}}) \;\land\; \Big((\text{TPOT}_i = \text{None} \land K_i \le 1) \lor (\text{TPOT}_i \le L_{\text{tpot}})\Big)$$

Aggregate SLO Goodput uses **total requests $N$** (including failed requests!) as the denominator:

$$\text{SLOGoodput}_{\%} = 100 \times \frac{\sum_{i=1}^{N} \mathbf{1}[\text{MeetsSLO}(i)]}{N}, \qquad \text{SLOGoodput}_{\text{rps}} = \frac{\sum_{i=1}^{N} \mathbf{1}[\text{MeetsSLO}(i)]}{D}$$

---

## 3. Module Architecture & Data Flow

`infergrid_bench` is organized into five cohesive modules forming a clean DAG:

```mermaid
flowchart TD
    CLI["cli.py\n(infergrid-bench compare | burst,\nrich tables, --assert-prefix-beats-rr)"]
    Runner["runner.py\n(Async httpx SSE client,\nconcurrency & scheduled modes, warmups)"]
    Workloads["workloads.py\n(Shared-prefix multi-tenant generator,\nZipf skew, Poisson & burst schedules)"]
    Stats["stats.py\n(RequestResult, RunSummary,\npercentile, SLO goodput, report.md)"]
    Plots["plots.py\n(Headless Agg Matplotlib:\nPareto, TTFT CDF, Goodput bars)"]

    CLI --> Workloads
    CLI --> Runner
    CLI --> Stats
    CLI --> Plots
    Runner --> Workloads
    Runner --> Stats
    Plots --> Stats
```

### Policy Sweep Lifecycle (`infergrid-bench compare`)

```mermaid
sequenceDiagram
    participant CLI as cli.py (compare)
    participant WL as workloads.py
    participant Run as runner.py (httpx AsyncClient)
    participant Rtr as infergrid-router (Go)
    participant Out as stats.py + plots.py

    CLI->>WL: generate_shared_prefix_workload(seed)
    WL-->>CLI: Deterministic PromptSample[N] (reused across all policies)
    loop For each concurrency c in --concurrencies
        loop For each policy p in --policies
            opt warmup > 0
                Run->>Rtr: Warmup SSE requests (X-InferGrid-Policy: p)
                Note over Run: Discarded before sweep_start timer
            end
            Run->>Rtr: N async SSE requests bounded by Semaphore(c)
            Rtr-->>Run: SSE chunks + X-InferGrid-Replica + X-InferGrid-Prefix-Match
            Run-->>CLI: list[RequestResult] + RunSummary
        end
    end
    CLI->>Out: Write raw.jsonl, summary.json, report.md, 3 PNG charts
    opt --assert-prefix-beats-rr
        CLI->>CLI: Assert prefix-kv-aware p99 TTFT < round-robin at max(c)
    end
```

---

## 4. Workload Methodology (`workloads.py`)

### Why Multi-Tenant Shared-Prefix Workloads Expose Round-Robin Cache Thrashing

Real enterprise LLM deployments (RAG pipelines, coding agents, customer-support copilots, tool-use agents) typically attach a **long, tenant-specific system prompt / knowledge context** (1,000–4,000 tokens) ahead of a short, unique user turn (~20–60 tokens).

Consider $N_{\text{rep}}$ vLLM replicas with Automatic Prefix Caching enabled serving $M$ distinct tenants:

- Under **`round-robin`**, consecutive requests from the same tenant are sprayed across all $N_{\text{rep}}$ replicas. Each tenant's prefix must be replicated $N_{\text{rep}}$ times across cluster VRAM — shrinking effective aggregate prefix-cache capacity by $N_{\text{rep}}\times$ and causing frequent LRU eviction thrashing whenever $M \cdot \text{blocks}_{\text{tenant}} > \text{KV}_{\text{replica}}$.
- Under **`least-queue`**, requests avoid congested replicas, but still land arbitrarily on cold replicas whenever multiple backends are lightly loaded, forfeiting prefill reuse.
- Under **`prefix-kv-aware`**, InferGrid steers repeat requests for tenant $k$ back to the warm replica already holding tenant $k$'s KV blocks — cutting prefill compute by up to $\frac{S}{S + U}$ — while shedding load via the quadratic saturation penalty whenever that replica's KV utilization exceeds `0.90`.

### Prefix Block Alignment & Tenant Isolation

`generate_shared_prefix_workload()` generates `num_tenants` rich, pure-ASCII multi-paragraph technical RAG contexts sized to **exact `system_prompt_tokens * 4` bytes** (matching the router and simulator's 64-byte $\approx$ 16-token block stride):

- Every tenant prompt embeds its unique cell namespace (e.g., `ns=c8-prefix-kv-aware`) and tenant discriminator at **byte offset 0** (`[ns=...|T0000|tenant-00|...]`), guaranteeing both zero first-64-byte block hash collisions across tenants *and* zero cross-policy KV-cache bleed between sequential cells in `infergrid-bench compare` (while keeping the exact same RNG tenant-arrival sequence across policies for paired variance reduction). Pass `--no-isolate-prefixes` to opt out.
- Every request appends a unique seeded user query (`[req-00042|case-...]`), ensuring only the shared system prefix is reusable while decode paths remain distinct.
- Setting `--zipf-skew > 0` samples tenants from a discrete Zipf distribution $p_k \propto (k + 1)^{-\alpha}$, modeling skewed production workloads where a few hot tenants dominate traffic (and stressing anti-thrashing saturation shedding!).

### Theoretical Prefix-Reuse Potential (`expected_prefix_sharing_ratio`)

Given $N$ requests, $M$ tenants with selection probabilities $p_0, \dots, p_{M-1}$, shared system prompt length $S$ tokens, and user query length $U$ tokens (default `32`), the expected number of distinct tenants seen at least once is:

$$\mathbb{E}[\text{distinct}] = \sum_{k=0}^{M-1} \left(1 - (1 - p_k)^N\right)$$

Each distinct tenant incurs one unavoidable cold prefill miss on its first request; all remaining $N - \mathbb{E}[\text{distinct}]$ requests are theoretically cache-hittable. Multiplying the repeat-request ratio by the shared prefix token fraction gives the exact analytical upper bound on prompt-token prefix reuse:

$$\text{ReuseRatio} = \frac{N - \mathbb{E}[\text{distinct}]}{N} \cdot \frac{S}{S + U} \in [0, 1]$$

### Arrival Modes & Warmup Controls

1. **Closed-Loop Concurrency Sweep (`compare`):** Bounds in-flight requests with `asyncio.Semaphore(concurrency)` across `--concurrencies` (e.g., `4,8,16`). Ideal for mapping each policy's throughput-vs-latency Pareto frontier and finding the saturation knee.
2. **Open-Loop Poisson Arrivals (`generate_poisson_delays` + `run_scheduled_benchmark`):** Schedules arrivals via seeded exponential inter-arrival delays (`random.Random(seed).expovariate(rps)` with `0.0` for request 0), avoiding closed-loop coordinated omission when measuring steady-state queueing latency.
3. **Step-Function Burst Schedule (`burst` / `generate_burst_schedule`):** Emits piecewise-constant Poisson timestamps across three phases — Baseline (`[0, baseline_s)` at `baseline_rps`) $\to$ Burst (`[baseline_s, baseline_s + burst_s)` at `burst_rps`) $\to$ Cooldown (`[baseline_s + burst_s, total)` at `baseline_rps`) — specifically engineered to trigger KEDA scale-out on `vllm:num_requests_waiting` / `vllm:kv_cache_usage_perc` and measure post-scale recovery.
4. **Warmup Control (`--warmup`):** Sends `--warmup N` unmeasured requests before starting the sweep clock to establish HTTP keep-alive connections and prime steady-state caches. Pass `--warmup 0` to explicitly measure cold-start behavior or keep-cold comparisons.

---

## 5. Async SSE Runner Hygiene (`runner.py`)

Benchmarking streaming LLMs in Python introduces subtle client-side measurement pitfalls that `runner.py` explicitly prevents:

- **Generous connection pool sizing:** Creates `httpx.Limits(max_connections=max(concurrency * 2, 64), max_keepalive_connections=max(concurrency * 2, 64))` so the client connection pool never becomes an artificial bottleneck ahead of the router.
- **Explicit split timeouts:** Uses `httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=30.0)` so slow prefill under saturation does not prematurely trip a short default 5s read timeout while broken upstream connections still fail cleanly.
- **Keep-alive-friendly `[DONE]` draining:** Records `t_end` immediately when `data: [DONE]` arrives, then lets trailing blank lines finish draining so `httpx` returns the TCP socket to the keep-alive pool instead of tearing down connections.
- **Header observability capture:** Sends `X-InferGrid-Policy: <policy>` on every request and captures `X-InferGrid-Replica` and `X-InferGrid-Prefix-Match` from response headers for replica-balance and prefix-hit correlation.
- **Fault isolation:** Catches HTTP non-2xx responses (reading a bounded 256-char snippet so connections release cleanly), empty 0-token SSE streams, `httpx.HTTPError` (`ConnectError`, `ReadTimeout`, `RemoteProtocolError`), `TimeoutError`, and `OSError` into `RequestResult(ok=False, error=...)` without aborting the sweep, while always allowing `asyncio.CancelledError` to propagate.

---

## 6. Interpreting Artifacts & Plots (`plots.py`)

Every `compare` or `burst` invocation writes six reproducible artifacts into `--output-dir`:

| Artifact | Format | Purpose |
| :--- | :--- | :--- |
| `raw.jsonl` | NDJSON (`RequestResult`) | Full per-request audit trail (TTFT, TPOT, E2E, replica, prefix match, errors) for custom slicing |
| `summary.json` | JSON (`list[RunSummary]`) | Machine-readable aggregate statistics per `(concurrency, policy)` for CI checks or dashboards |
| `report.md` | GitHub-Flavored Markdown | Ready-to-embed summary tables + `prefix-kv-aware` relative deltas vs. `round-robin` and `least-queue` + replica request split |
| `pareto_throughput_vs_p99_ttft.png` | PNG (150 DPI, headless `Agg`) | **Pareto frontier:** Output tok/s (x-axis) vs. p99 TTFT ms (y-axis), annotated with concurrency `c=...`, horizontal dashed SLO line, and shaded SLO-compliant region |
| `ttft_cdf_comparison.png` | PNG (150 DPI, headless `Agg`) | **Empirical TTFT CDF** at peak concurrency across all policies with p99 legend values, vertical SLO threshold line, and p50/p95/p99 reference guides |
| `goodput_comparison.png` | PNG (150 DPI, headless `Agg`) | **Grouped bar chart** of SLO Goodput (%) across concurrency levels per policy with value annotations |

### How to Read the Charts

1. **Pareto Curve (`pareto_throughput_vs_p99_ttft.png`):** Better operating points lie **down and to the right** (higher output tok/s at lower p99 TTFT). A policy whose curve stays inside the shaded green region below the red dashed SLO line at higher concurrency delivers strictly higher usable cluster capacity.
2. **TTFT CDF (`ttft_cdf_comparison.png`):** Better curves lie **further to the left and climb steeper** toward `100%` before intersecting the vertical dashed SLO TTFT line. A sharp bimodal "staircase" on `round-robin` directly visualizes the split between lucky prefix hits (left step) and cold-replica misses (right step).
3. **Goodput Bar Chart (`goodput_comparison.png`):** Shows the exact concurrency knee where `round-robin` and `least-queue` begin violating interactive SLOs while `prefix-kv-aware` sustains high goodput by eliminating redundant prefill work.

All plots use a colorblind-safe Okabe-Ito palette (`round-robin` vermilion, `least-queue` blue, `prefix-kv-aware` bluish green), headless `matplotlib.use("Agg")` rendering (zero X11/Wayland dependency), and guaranteed `plt.close(fig)` cleanup.

---

## 7. CLI Reference (`infergrid-bench`)

### `infergrid-bench compare`

Sweeps one or more routing policies across concurrency levels on an identical seeded shared-prefix workload.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--base-url` | `http://127.0.0.1:8080` | Target router or vLLM OpenAI base URL (`http://` or `https://`) |
| `--policies` | `round-robin,least-queue,prefix-kv-aware` | Comma-separated routing policies sent in `X-InferGrid-Policy` |
| `--concurrencies` | `4,8,16` | Comma-separated positive concurrency levels |
| `--model` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | Model identifier sent in OpenAI JSON request payloads |
| `--requests` | `48` | Measured requests per `(policy, concurrency)` cell |
| `--tenants` | `8` | Number of distinct multi-tenant shared system prompts |
| `--system-tokens` | `1024` | Target token length per tenant system prompt (`~4 bytes/token`) |
| `--max-tokens` | `32` | Maximum output tokens per completion |
| `--zipf-skew` | `0.0` | Tenant Zipf exponent (`0.0` = uniform; e.g. `1.1` = hot-tenant skew) |
| `--slo-ttft-ms` | `500.0` | TTFT SLO threshold in milliseconds |
| `--slo-tpot-ms` | `50.0` | TPOT SLO threshold in milliseconds |
| `--warmup` | `4` | Warmup requests per cell excluded from stats (`0` disables warmup) |
| `--seed` | `42` | Deterministic RNG seed for workload generation |
| `--output-dir` | `results/latest` | Output directory for JSONL, JSON, Markdown report, and 3 PNGs |
| `--assert-prefix-beats-rr` | `false` | CI/E2E gate: exits code `2` unless `prefix-kv-aware` has strictly lower p99 TTFT than `round-robin` at peak concurrency |
| `--no-isolate-prefixes` | `false` | Disable per-cell byte-0 prefix namespacing (by default each `(concurrency, policy)` cell uses a distinct namespace to prevent cross-policy KV-cache bleed) |

### `infergrid-bench burst`

Runs a three-phase step-function arrival schedule (`baseline -> burst -> cooldown`) to trigger KEDA autoscaling and capture latency recovery.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--base-url` | `http://127.0.0.1:8080` | Target router or vLLM OpenAI base URL |
| `--policy` | `prefix-kv-aware` | Routing policy (`round-robin`, `least-queue`, or `prefix-kv-aware`) |
| `--model` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | Model identifier sent in OpenAI request payloads |
| `--baseline-rps` | `2.0` | Steady-state arrival rate (requests/sec) during baseline and cooldown |
| `--burst-rps` | `12.0` | Elevated arrival rate (requests/sec) during the burst phase |
| `--baseline-s` | `15.0` | Baseline phase duration (seconds) |
| `--burst-s` | `30.0` | Burst phase duration (seconds) |
| `--cooldown-s` | `20.0` | Cooldown phase duration (seconds) |
| `--tenants` | `8` | Number of distinct tenant shared system prompts |
| `--system-tokens` | `1024` | Target token length per tenant system prompt |
| `--max-tokens` | `32` | Maximum output tokens per completion |
| `--zipf-skew` | `0.0` | Tenant Zipf skew exponent |
| `--max-concurrency` | `64` | Client-side safety cap on simultaneous in-flight requests |
| `--slo-ttft-ms` | `500.0` | TTFT SLO threshold in milliseconds |
| `--slo-tpot-ms` | `50.0` | TPOT SLO threshold in milliseconds |
| `--warmup` | `0` | Optional warmup requests prior to `t = 0` |
| `--seed` | `42` | Deterministic RNG seed for arrival schedule and prompts |
| `--output-dir` | `results/burst` | Output directory for artifacts and charts |

---

## 8. Reproducible Invocation Commands

### Run Unit Tests and Linter

```bash
cd benchmark
uv sync --all-extras
uv run pytest -v
uv run ruff check src tests
```

### Local Multi-Replica Simulator + Go Router Comparison

With 3 `infergrid-sim` instances (`:8001`, `:8002`, `:8003`) behind `infergrid-router` (`:8080`):

```bash
cd benchmark
uv run infergrid-bench compare \
  --base-url http://127.0.0.1:8080 \
  --policies round-robin,least-queue,prefix-kv-aware \
  --concurrencies 6,12,18 \
  --model Qwen/Qwen2.5-7B-Instruct-AWQ \
  --requests 72 \
  --tenants 12 \
  --system-tokens 1200 \
  --max-tokens 32 \
  --slo-ttft-ms 500 \
  --slo-tpot-ms 50 \
  --warmup 6 \
  --seed 42 \
  --output-dir ../results/local-sim \
  --assert-prefix-beats-rr
```

### Real GCP NVIDIA L4 Cluster (`gpu-prod` Overlay)

Port-forward the router Service from the K3s cluster (or point `--base-url` directly at the router NodePort/Ingress):

```bash
kubectl -n infergrid port-forward svc/infergrid-router 8080:8080
```

In a second terminal, run a shared-prefix policy comparison with realistic Zipfian multi-tenant skew:

```bash
cd benchmark
uv run infergrid-bench compare \
  --base-url http://127.0.0.1:8080 \
  --policies round-robin,least-queue,prefix-kv-aware \
  --concurrencies 4,8,16,32 \
  --model Qwen/Qwen2.5-7B-Instruct-AWQ \
  --requests 96 \
  --tenants 12 \
  --system-tokens 2048 \
  --max-tokens 64 \
  --zipf-skew 1.0 \
  --slo-ttft-ms 500 \
  --slo-tpot-ms 50 \
  --warmup 8 \
  --seed 42 \
  --output-dir ../results/gcp-l4 \
  --assert-prefix-beats-rr
```

### KEDA Scale-Out & Cooldown Burst Test

```bash
cd benchmark
uv run infergrid-bench burst \
  --base-url http://127.0.0.1:8080 \
  --policy prefix-kv-aware \
  --model Qwen/Qwen2.5-7B-Instruct-AWQ \
  --baseline-rps 2.0 \
  --burst-rps 14.0 \
  --baseline-s 20 \
  --burst-s 60 \
  --cooldown-s 40 \
  --tenants 8 \
  --system-tokens 1536 \
  --max-tokens 48 \
  --output-dir ../results/keda-burst
```
