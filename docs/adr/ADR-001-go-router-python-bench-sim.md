# ADR-001: Go Control-Plane Router and Python Simulator/Benchmark Split

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

InferGrid spans two fundamentally different software workloads with sharply diverging runtime, concurrency, and ecosystem requirements:

1. **The Inference Control-Plane Router (`router/`):** Sits on the critical path of every LLM request. It must hold hundreds to thousands of simultaneous long-lived HTTP/1.1 Server-Sent Events (SSE) streams, perform microsecond-scale prefix trie lookups and dynamic LRU evictions against a shared in-memory state table, run background Prometheus `/metrics` scrapers every `500ms` per backend pod, watch Kubernetes `discovery.k8s.io/v1` `EndpointSlice` objects in real time, and run in a minimal, hardened container with predictable tail latency.
2. **The vLLM Simulator (`simulator/`) and Async Benchmarking Suite (`benchmark/`):** Must faithfully emulate vLLM's OpenAI HTTP/SSE surface and `vllm:*` Prometheus exposition, generate statistically controlled Poisson and shared-prefix load patterns, compute p50/p95/p99 TTFT/TPOT/SLO goodput metrics, and render publication-quality Pareto and empirical CDF charts — while iterating rapidly to calibrate simulator physics against real GPU runs.

Choosing a single language across both domains would compromise either the data-plane routing latency and Kubernetes integration or the ergonomics of ML simulation and scientific analysis.

## Decision

InferGrid uses a **polyglot two-language architecture**:

- **Go (`go 1.24+`, module target `go 1.24`, verified on host Go 1.27, `router/`)** for the production inference router, compiled as a static binary (`CGO_ENABLED=0`) packaged in `gcr.io/distroless/static-debian12:nonroot`.
- **Python 3.12+ (`uv`, `simulator/` and `benchmark/`)** for the faithful vLLM simulator (`FastAPI`, `uvicorn`, `prometheus_client`) and async benchmarking/Pareto plotting suite (`httpx`, `asyncio`, `pydantic`, `matplotlib`, `rich`).

### Why Go for the Control-Plane Router

1. **Zero-GIL Shared-Memory Concurrency for Long-Lived SSE Streams:** Go goroutines start at ~2 KiB of stack and multiplex cleanly onto OS threads without a Global Interpreter Lock (GIL). A single Go router process holds thousands of concurrent streaming responses (`http.Flusher`) alongside one background metrics-scraper goroutine per vLLM replica and an active Kubernetes informer — all sharing a single in-memory prefix trie, per-replica LRU, and atomic `InFlight` table with microsecond `sync.RWMutex` read latency and sub-millisecond GC pauses.
2. **Native Kubernetes & Cloud-Native Libraries:** `k8s.io/client-go` (`SharedInformer` for `EndpointSlice`), `github.com/prometheus/client_golang`, `github.com/prometheus/common/expfmt`, and `go.opentelemetry.io/otel` are first-class Go libraries maintained directly by the Kubernetes, Prometheus, and OpenTelemetry projects. There is zero schema lag or wrapper impedance mismatch.
3. **Hardened, Static Distroless Footprint:** A statically linked `CGO_ENABLED=0` Go binary runs on `gcr.io/distroless/static-debian12:nonroot` (~15–20 MiB total image) with a read-only root filesystem, no shell, no libc vulnerability surface, and sub-second container startup.
4. **Built-In Concurrency Verification:** `go test -race` deterministically catches data races across concurrent prefix trie mutations, dynamic LRU evictions, atomic in-flight updates, circuit breaker state transitions, and informer callbacks on every CI run.

### Why Python for the Simulator and Benchmark Suite

1. **ML/LLM Ecosystem Parity:** Upstream vLLM itself is built around Python, FastAPI/Uvicorn, and `prometheus_client`. Mirroring that stack in `simulator/` makes exact OpenAI SSE formatting and exact `vllm:*` Prometheus exposition natural and concise.
2. **Scientific Analysis & Publication-Quality Visualization:** `benchmark/` uses `asyncio` + `httpx` for deterministic Poisson and concurrency-sweep load drivers, `pydantic` for validated result schemas, and headless `matplotlib` (`Agg` backend) to generate Pareto frontier curves, TTFT CDF plots, and SLO goodput comparisons directly from `infergrid-bench compare`.
3. **Fast Calibration Loop:** Fitting simulator parameters (`prefill_ms_per_token`, `base_itl_ms`, `batch_contention_factor`, `total_kv_blocks`) against real NVIDIA L4 vLLM traces takes seconds with Python + `uv` + `pytest` + `ruff`.

## Alternatives Considered

### Alternative 1: All-Python Stack (FastAPI / Uvicorn Router + Simulator + Benchmark)
- **Pros:**
  - Single language and toolchain across the repository; chunking/hashing logic could be imported directly between router and simulator.
  - Lower upfront language context switching for ML-only contributors.
- **Cons:**
  - **Broken shared-state model at scale:** Python's GIL forces high-throughput FastAPI deployments to run multiple OS worker processes (`uvicorn --workers N`). Multi-process workers cannot share an in-memory block-prefix trie, dynamic LRU, or atomic `InFlight` counter without introducing external Redis IPC on every routing decision — adding network hops, serialization overhead, and another failure domain on the critical path.
  - **Higher memory and latency overhead:** Async Python HTTP proxying carries significantly higher RSS per active SSE stream and event-loop jitter under JSON/hashing CPU work.
  - **Weaker Kubernetes client ergonomics:** Python Kubernetes clients lack the maturity and typed informer guarantees of Go's `client-go` `SharedInformer` cache.
  - **Larger runtime attack surface:** Python container images (~150–250 MiB) carry an interpreter, shared libraries, and OS packages compared to a ~20 MiB distroless static Go image.

### Alternative 2: All-Rust Stack (Axum / Tokio Router + Rust Simulator & Benchmarker)
- **Pros:**
  - Deterministic, GC-free tail latency and minimal memory footprint.
  - Strong compile-time memory safety and fearless concurrency.
- **Cons:**
  - **Slower development velocity for cyclic graph structures:** Maintaining a parent-linked prefix trie cross-indexed with a per-replica doubly-linked LRU (`*trieNode <-> *list.Element`) requires `Rc`/`RefCell`, arena indexing, or `unsafe` pointer plumbing in Rust, adding complexity without meaningful real-world latency gain over Go's sub-10 microsecond lookup (compared against 50–500 ms LLM TTFT).
  - **Kubernetes ecosystem friction:** `kube-rs` is capable but less ubiquitous in Kubernetes control-plane engineering than official `k8s.io/client-go`.
  - **Poor scientific plotting ergonomics:** Replacing Matplotlib/Python for benchmark analysis and plotting degrades chart quality and calibration speed.

### Alternative 3: Envoy Proxy with External Processing (`ext_proc`) or Proxy-WASM Filter
- **Pros:**
  - Battle-tested production L7 HTTP/2 and TLS proxy core.
- **Cons:**
  - **Network hop or sandbox limitations:** An `ext_proc` sidecar adds gRPC round-trip latency and deployment complexity on every request. Proxy-WASM filters run inside isolated per-worker VMs without direct background HTTP scraping (`GET /metrics`) or unified shared-memory LRU structures.
  - **Obscured scheduling logic:** Core KV-aware scheduling algorithms become buried beneath Envoy xDS/LDS/CDS configuration boilerplate rather than clean, unit-testable Go packages.

## Consequences & Trade-offs

- **Positive:** Each plane uses the best tool for its workload — Go delivers a fast, race-tested, static Kubernetes-native control-plane router with unified in-memory state, while Python delivers agile simulation and publication-grade benchmarking.
- **Trade-off (Polyglot Maintenance):** CI and local developer workflows must manage both Go (`go 1.24+`, module target `go 1.24`, verified on host Go 1.27) and Python (`uv`). Mitigated by providing a unified `Makefile` (`make test-go`, `make test-py`, `make lint`) and parallel GitHub Actions CI jobs.
- **Trade-off (Cross-Language Hash Parity):** Both `router/internal/prefix/chunker.go` (Go) and `simulator/src/infergrid_sim/kv_cache.py` (Python) implement 64-byte chained FNV-1a prefix chunking. Any change to canonicalization or hashing must be kept synchronized and verified via shared unit test vectors.

## Verification Criteria

1. `cd router && go test -race -cover ./...` passes with zero data races across `config`, `discovery`, `metrics`, `prefix`, `scheduler`, `telemetry`, and `proxy`.
2. `router/Dockerfile` builds a static `CGO_ENABLED=0` distroless non-root container image cleanly.
3. Router scheduling overhead (`infergrid_router_routing_decision_seconds`) remains below `1 ms` at p99 under multi-concurrency benchmarks.
4. `cd simulator && uv run pytest -v && uv run ruff check src tests` and `cd benchmark && uv run pytest -v && uv run ruff check src tests` both pass cleanly.
