# InferGrid: Production LLMOps & KV-Cache-Aware Inference Platform — Architecture & Design Specification

**Date:** 2026-12-19
**Status:** Draft for User Review
**Target Repository:** `git@github.com:Archer-SN/infergrid.git` (Public)

---

## 1. Purpose & Engineering Goals

**InferGrid** is an end-to-end, production-grade LLMOps and GPU inference infrastructure platform designed to serve open-weight Large Language Models (LLMs) on Kubernetes with measurable tail-latency improvements, full-stack observability, declarative GitOps delivery, and reproducible bare-metal/cloud GPU provisioning.

### Core Objectives
1. **Minimize Time-To-First-Token (TTFT) & Maximize Goodput Under Shared-Prefix Workloads:** Route inference traffic using a custom Go control-plane router that combines fixed-stride block-prefix trie tracking, per-replica dynamic-capacity LRU KV-cache residency modeling, and live vLLM Prometheus telemetry (`vllm:kv_cache_usage_perc` / V0 alias `vllm:gpu_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`).
2. **Prove Systems Claims Quantitatively:** Compare `round-robin`, `least-queue`, and `prefix-kv-aware` policies on the exact same cluster via runtime header switching (`X-InferGrid-Policy`), measuring TTFT (p50/p95/p99), TPOT/ITL, throughput (tok/s), and SLO goodput — both locally at zero cloud cost (faithful vLLM simulator on `kind`) and on real NVIDIA L4 GPUs in GCP.
3. **Full-Stack Infrastructure & GitOps Discipline:** Provision ephemeral GCP L4 GPU VMs via Terraform, configure Linux/NVIDIA/DCGM/K3s idempotently via Ansible, deploy workloads declaratively with Kustomize + KEDA + ArgoCD, monitor with Prometheus + Grafana + OpenTelemetry/Jaeger, and verify continuously with GitHub Actions CI.
4. **Decision-Driven Documentation:** Explain the *why* behind every subsystem through Architecture Decision Records (`docs/adr/`), component internals guides (`docs/components/`), and actionable SRE runbooks (`docs/runbooks/`).

---

## 2. System Architecture & Data Flow

```mermaid
flowchart LR
    Client["Client / Async Benchmark Suite (Python)"] -->|"OpenAI API + SSE\n(X-InferGrid-Policy)"| Router["InferGrid Router (Go)\nBlock-Prefix Trie/LRU + Live Scorer"]

    subgraph K8s["Kubernetes Cluster (local-kind or GCP K3s + L4 GPUs)"]
        K8sAPI["K8s API (EndpointSlices)"] -.->|"SharedInformer Watch"| Router
        Router -->|"Live /metrics scrape (500ms)"| V1["vLLM Replica 1\n(or Simulator)"]
        Router -->|"Live /metrics scrape (500ms)"| V2["vLLM Replica N\n(or Simulator)"]
        Router -->|"Prefix-aware SSE Proxy"| V1
        Router -->|"Prefix-aware SSE Proxy"| V2

        V1 --> Prom["Prometheus + Alertmanager"]
        V2 --> Prom
        Router --> Prom
        DCGM["NVIDIA DCGM Exporter\n(gpu-prod overlay)"] --> Prom
        Prom --> Graf["Grafana\n(Provisioned JSON Dashboards)"]
        Prom --> KEDA["KEDA ScaledObject\n(Queue & KV-Cache Scaling)"]
        KEDA -.->|"Scale vLLM Deployment"| V2

        Router -->|"OTLP gRPC/HTTP Spans"| OTel["OTel Collector -> Jaeger"]
        Argo["ArgoCD (App-of-Apps)"] -.->|"GitOps Sync Waves"| K8s
    end

    TF["Terraform (GCP L4 VMs)"] -->|"Generates Inventory"| Ans["Ansible Roles\n(Linux, NVIDIA, DCGM, K3s)"]
    Ans -.->|"Bootstraps Nodes"| K8s
```

### Request Lifecycle
1. **Ingress:** Client sends `POST /v1/chat/completions` or `POST /v1/completions` (streaming `stream: true` or non-streaming) to the Go router, optionally specifying `X-InferGrid-Policy: round-robin | least-queue | prefix-kv-aware`.
2. **Prefix Canonicalization & Token-Block Chunking:** Router extracts the request's system/user message prefix from the JSON payload (without mutating the forwarded body bytes), canonicalizes it, and slices it into fixed-size 64-byte chunks (approximating vLLM's 16-token Automatic Prefix Caching block boundary).
3. **Replica Scoring & Selection:** Router queries its in-memory fixed-stride block-prefix trie to compute `prefix_match_ratio(r)` per healthy, non-circuit-broken replica `r`, combines it with live scraped vLLM metrics (`vllm:kv_cache_usage_perc` / V0 `vllm:gpu_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting`), and selects the highest-scoring replica according to the active policy.
4. **Unbuffered (Zero-Buffering) SSE Streaming & Telemetry:** Router opens an upstream request, forwards raw headers/body verbatim, starts an OpenTelemetry span (`infergrid.upstream_stream`), flushes SSE chunks immediately (`http.Flusher`) upon arrival while passively observing lines in userspace, records TTFT on first content token and approximate TPOT on completion, and updates the selected replica's block-prefix trie + LRU KV-cache residency state.
5. **Closed-Loop Scaling & Alerting:** Prometheus scrapes router, vLLM, and DCGM metrics; KEDA (`metricType: Value`, `pollingInterval: 10`) scales vLLM replicas when `max(vllm:num_requests_waiting)` or `avg(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc)` crosses thresholds; Alertmanager fires on KV saturation, preemptions, TTFT SLO breaches, or GPU XID errors.

---

## 3. Repository Layout & Milestone Decomposition

InferGrid is organized as a cohesive monorepo divided into four independently verifiable milestones. Each milestone yields working code, automated tests, and documentation before advancing to the next.

```text
infergrid/
├── router/                     # Milestone 1: Go control-plane KV-aware router
│   ├── cmd/infergrid-router/   # CLI entrypoint, config loading, graceful shutdown
│   ├── internal/
│   │   ├── config/             # Typed configuration (YAML + env overrides + validation)
│   │   ├── discovery/          # Backend Provider interface (K8s EndpointSlice + Static)
│   │   ├── metrics/            # Per-replica vLLM /metrics scraper & Prometheus text parser
│   │   ├── prefix/             # Fixed-stride block-prefix trie + per-replica dynamic-capacity LRU
│   │   ├── scheduler/          # Pluggable routing policies (RR, Least-Queue, Prefix-KV)
│   │   ├── proxy/              # SSE streaming reverse proxy, circuit breaker, pre-byte retry
│   │   └── telemetry/          # Prometheus exporter + OpenTelemetry tracer setup
│   ├── Dockerfile              # Multi-stage static Go build -> distroless/static
│   └── go.mod
├── simulator/                  # Milestone 1: Faithful vLLM simulator (Python/FastAPI)
│   ├── src/infergrid_sim/      # KV-cache block table, LRU prefix cache, TTFT/ITL model, /metrics
│   ├── tests/                  # Pytest unit tests for prefix hit & preemption physics
│   ├── Dockerfile
│   └── pyproject.toml
├── benchmark/                  # Milestone 1: Async load generator & Pareto analyzer (Python)
│   ├── src/infergrid_bench/    # Poisson/concurrency/shared-prefix drivers, SLO & plots
│   ├── tests/                  # Pytest unit tests for metric math & SLO goodput
│   └── pyproject.toml
├── k8s/                        # Milestone 2: Kustomize base + environment overlays
│   ├── base/                   # vLLM Deployment/Svc/PDB, Router Deployment/Svc/RBAC, KEDA
│   └── overlays/
│       ├── local-kind/         # Simulator pods (3 replicas), local images, fast scrape
│       └── gpu-prod/           # Real vLLM + GPU limits/tolerations + per-node HF hostPath cache + DCGM
├── observability/              # Milestone 2: Prometheus rules, Grafana dashboards, OTel/Jaeger
│   ├── prometheus/             # Scrape configs, ServiceMonitors, Alertmanager rules
│   ├── grafana/                # Provisioned dashboard JSONs (Inference/Router + vLLM/GPU)
│   └── tracing/                # OTel Collector + Jaeger manifests
├── gitops/                     # Milestone 3: ArgoCD root App-of-Apps & ApplicationSet
├── terraform/                  # Milestone 3: GCP VPC, firewall, CPU master + N× L4 GPU VMs
│   └── gcp-gpu-cluster/
├── ansible/                    # Milestone 3: Idempotent GPU node & K3s provisioning roles
│   ├── inventory/              # Static example + Terraform-generated gcp.ini (gitignored)
│   ├── playbooks/              # site.yml, verify-gpu.yml
│   └── roles/
│       ├── base_linux/         # Sysctl tuning, swap off, fd limits, NTP
│       ├── nvidia_gpu/         # Driver, nvidia-container-toolkit, containerd runtime
│       ├── dcgm_exporter/      # NVIDIA DCGM exporter setup & health check
│       └── k3s_cluster/        # K3s server/agent, GPU taints/labels, device plugin
├── scripts/                    # Milestone 1–4: Kind bootstrap, E2E smoke test, chaos drill
├── results/                    # Milestone 1 & 4: Captured local & GCP L4 benchmark artifacts
├── docs/                       # Built continuously alongside every milestone
│   ├── architecture.md         # End-to-end system guide & design rationale
│   ├── adr/                    # ADR-001 through ADR-005
│   ├── components/             # Deep-dive docs per subsystem
│   ├── runbooks/               # 4 operational SRE runbooks
│   └── superpowers/specs/      # This specification
├── .github/workflows/ci.yml    # Milestone 3: Go race, pytest, lint, terraform, kubeconform
├── Makefile                    # Unified developer commands
├── LICENSE                     # MIT
└── README.md                   # Portfolio overview, architecture diagram, benchmark results
```

---

## 4. Component Specifications & Interfaces

### 4.1 Go Control-Plane Router (`router/`)

Every internal package communicates through minimal, explicit interfaces so internals can change without rippling across packages.

#### `internal/discovery`
- **Interface:**
  ```go
  type Endpoint struct {
      ID      string // Stable pod name or host:port identifier
      Address string // Base URL, e.g. "http://10.244.0.12:8000"
  }
  type Provider interface {
      Run(ctx context.Context) error
      Endpoints() []Endpoint
      Subscribe() <-chan []Endpoint // Coalesced snapshot updates on add/remove
  }
  ```
- **Implementations:**
  - `EndpointSliceProvider`: Uses `k8s.io/client-go` SharedInformer filtered by label `kubernetes.io/service-name=<vllm-service>` in the configured namespace. Only includes endpoints with `Conditions.Ready == true` and `Serving != false`.
  - `StaticProvider`: Parses comma-separated URLs or YAML list; emits one initial snapshot for local dev and deterministic unit tests.

#### `internal/metrics`
- **Scraped vLLM Metrics** (compatible with vLLM V1 v0.8+ default and V0 v0.6+ Prometheus exposition):
  - `vllm:kv_cache_usage_perc` (primary vLLM V1 metric, float64 in `[0.0, 1.0]`; falls back to V0 alias `vllm:gpu_cache_usage_perc`).
  - `vllm:num_requests_running` (float64).
  - `vllm:num_requests_waiting` (float64).
  - `vllm:prefix_cache_hits_total` & `vllm:prefix_cache_queries_total` (optional counters for observability correlation).
- **Behavior:** One polling goroutine per active endpoint (configurable interval, default `500ms`, scrape timeout `400ms`). Uses `github.com/prometheus/common/expfmt` to decode Prometheus text exposition cleanly across labels and float formats. Tracks `ConsecutiveFailures` and `LastSuccess`; after `StaleThreshold` (default 3 missed scrapes), marks snapshot `Stale = true`, causing the scheduler to apply a staleness penalty and prefer fresh replicas.

#### `internal/prefix`
- **Chunking:** Canonicalizes the extracted prompt string (`messages` array for `/v1/chat/completions` or `prompt` field for `/v1/completions`) and hashes sequential 64-byte blocks via standard-library FNV-1a (`hash/fnv.New64a`) into `[]uint64` block keys.
- **Data Structures:**
  - **Fixed-Stride Block-Prefix Trie:** Maps fixed 64-byte chained prefix block hash sequences to a set of `replicaID`s currently caching that prefix path (one 64-byte block key per edge, without path compression). Protected by `sync.RWMutex`.
  - **Per-Replica Dynamic-Capacity LRU (`ReplicaLRU`):** Tracks ordered prefix block sequences per replica up to `MaxBlocksPerReplica` (default `4096` for local dev; configurable upward such as `16384` in `gpu-prod` to match an L4's ~14–14.5 GB KV capacity). Whenever the metrics scraper reports live `vllm:kv_cache_usage_perc` (or V0 `vllm:gpu_cache_usage_perc`) utilization $u \ge 0.85$ (`EvictionPressureThreshold`), `ApplyKVPressure` idempotently clamps the shadow LRU target size to $\lfloor (1.0 - (u - 0.80)) \cdot \text{MaxBlocksPerReplica} \rfloor$ and evicts oldest entries only while `len(lru) > target` — modeling vLLM's real KV-cache eviction under pressure without geometric drain on repeated scrapes.
- **Query Output:** `MatchRatios(blocks []uint64, candidates []string) map[string]float64` returning the longest contiguous matched prefix ratio in `[0.0, 1.0]` for each candidate replica in $O(\text{len(blocks)})$.
- **Lifecycle:** Removing an endpoint via `discovery` immediately purges all of that replica's entries from the trie and frees its LRU.

#### `internal/scheduler`
- **Policies** (selectable per request via `X-InferGrid-Policy`, falling back to config default `prefix-kv-aware`):
  1. `round-robin`: Atomic lock-free counter modulo healthy endpoints.
  2. `least-queue`: Minimizes `num_requests_running + num_requests_waiting` (with local in-flight counter added to eliminate scrape-interval herding!).
  3. `prefix-kv-aware`: Computes for every healthy, non-ejected replica $r$:
     $$\text{EffectiveQueue}(r) = \text{Running}(r) + \text{Waiting}(r) + \text{LocalInFlightDelta}(r)$$
     $$\text{Score}(r) = w_p \cdot \text{PrefixMatchRatio}(r) - w_k \cdot \text{KVCacheUtil}(r) - w_q \cdot \min\left(1.0, \frac{\text{EffectiveQueue}(r)}{Q_{\text{norm}}}\right) - \text{Penalty}(r)$$
     - Default weights (configurable): $w_p = 1.0$, $w_k = 0.65$, $w_q = 0.50$, $Q_{\text{norm}} = 16$.
     - **Anti-thrashing saturation penalty:** When $\text{KVCacheUtil}(r) > 0.90$, adds a steep quadratic penalty $\text{Penalty}(r) = 2.0 \cdot \left(\frac{\text{KVCacheUtil}(r) - 0.90}{0.10}\right)^2$ so the router sheds load away from near-OOM replicas even if they hold a matching prefix, preventing vLLM KV preemptions.
     - **Anti-herding local accounting:** Immediately increments an atomic `InFlight(r)` counter upon selection (decremented on stream finish), preventing burst arrivals within a single 500 ms scrape window from stampeding onto one replica.
     - **Stale penalty:** Adds `0.75` penalty if metrics snapshot is stale.
     - **Deterministic tie-breaking:** Lowest `InFlight`, then randomized among exact ties to avoid cold-start skew.

#### `internal/proxy` & Error Handling
- **Streaming:** Preserves original request body bytes verbatim (only reads a bounded prefix window up to 64 KiB for chunk hashing), proxies `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, and flushes every SSE chunk immediately via `http.Flusher`.
- **TTFT / TPOT Observation:** Inspects SSE stream lines passively (`data: {...}` containing non-empty `delta.content` or `text`) to record the first-token timestamp (TTFT) and token-chunk count (approximate TPOT) in Prometheus histograms and OTel span events without adding buffering latency.
- **Circuit Breaker:** Per-replica state machine (`Closed` → `Open` after 3 consecutive dial/5xx failures → `HalfOpen` after exponential backoff `2s`..`30s` allowing 1 probe request).
- **Safe Retry Policy:** Retries *only* on connection/dial error or `502`/`503` received *before* any response bytes are written to the client (max 1 retry onto the next best healthy replica). Never retries after response headers/bytes have been flushed.
- **Error Responses:** Returns structured OpenAI-compatible JSON errors (`503 Service Unavailable` if zero healthy backends exist, `504 Gateway Timeout` on upstream header timeout, `400 Bad Request` on an unrecognized `X-InferGrid-Policy` header value listing valid policies).
- **Graceful Shutdown:** On `SIGINT`/`SIGTERM`, stops accepting new connections, marks `/readyz` unhealthy, and drains active SSE streams up to `ShutdownTimeout` (default `30s`).

#### `internal/telemetry`
- **Router Prometheus Metrics (`/metrics`):**
  - `infergrid_router_requests_total{policy, replica, status_code}`
  - `infergrid_router_routing_decision_seconds{policy}` (histogram)
  - `infergrid_router_predicted_prefix_match_ratio{policy}` (histogram)
  - `infergrid_router_ttft_seconds{policy, replica}` (histogram)
  - `infergrid_router_tpot_seconds{policy, replica}` (histogram)
  - `infergrid_router_e2e_latency_seconds{policy, replica}` (histogram)
  - `infergrid_router_backend_inflight{replica}` (gauge)
  - `infergrid_router_circuit_breaker_state{replica}` (gauge: 0=closed, 1=open, 2=half-open)
- **OpenTelemetry Tracing:** Configurable OTLP/gRPC exporter (`OTEL_EXPORTER_OTLP_ENDPOINT`, no-op when unset). Root span `infergrid.request` with child spans `infergrid.route` (attributes: policy, candidate count, winning replica, winning score, predicted prefix match ratio) and `infergrid.upstream_stream` (span event `first_token_received` with TTFT ms).
- **Health Endpoints:** `/healthz` (liveness: always 200 unless terminating), `/readyz` (readiness: 200 iff at least 1 healthy backend endpoint exists).

---

### 4.2 Faithful vLLM Simulator (`simulator/`)

A lightweight Python (`FastAPI` + `uvicorn` + `prometheus_client`) service exposing the exact OpenAI HTTP/SSE endpoints and exact `vllm:*` Prometheus metrics needed to exercise the entire Kubernetes, Router, KEDA, Prometheus, Grafana, and Benchmark stack locally on `kind` at zero cloud cost:
- **KV-Cache & Prefix Physics:** Maintains a bounded `total_kv_blocks` pool (default 256 blocks) split between active-request blocks and an LRU prefix-block cache.
- **Realistic Latency Model:**
  - Computes longest prefix match in the replica's local block cache.
  - **Prefill time (TTFT component):** Proportional to *uncached* prompt tokens (`uncached_tokens * prefill_ms_per_token`) + queueing delay when `running >= max_num_seqs`. A 90% prefix hit cuts prefill compute by ~90%, matching real vLLM Automatic Prefix Caching behavior.
  - **Decode time (TPOT/ITL):** Streams SSE chunks (`data: {"id":...,"choices":[{"delta":{"content":"..."}}]}`) at `base_itl_ms * (1 + batch_contention_factor * running)`.
  - **Preemption Simulation:** If KV utilization exceeds `0.95`, evicts oldest cached prefix blocks first; if active blocks still exceed capacity, pauses/re-queues the newest request and increments `vllm:num_preemptions_total`.
- **Exact vLLM Metrics Exposed (`/metrics`):** `vllm:kv_cache_usage_perc` (primary vLLM V1 metric, plus optional V0 alias `vllm:gpu_cache_usage_perc`), `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_preemptions_total`, `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total`, `vllm:time_to_first_token_seconds`, `vllm:time_per_output_token_seconds`, `vllm:e2e_request_latency_seconds`.
- **Chaos Hooks (disabled in `gpu-prod`):** Optional admin flag/env to simulate slow prefill, OOM/500 errors, or high KV pressure for deterministic circuit-breaker and KEDA autoscaling tests.

---

### 4.3 Async Benchmarking & Pareto Analysis Suite (`benchmark/`)

Python package (`httpx`, `asyncio`, `pydantic`, `matplotlib`, `rich`) providing reproducible inference benchmarking against either the local simulator cluster or real GCP L4 vLLM pods:
- **Workload Modes:**
  1. `shared-prefix`: Simulates multi-tenant agents/RAG with $M$ distinct long system prompts (e.g., 1,500–3,000 tokens each) randomly combined with unique short user questions, arriving via a Poisson process at configurable RPS $\lambda$.
  2. `concurrency-sweep`: Sweeps fixed concurrency levels (e.g., 4, 8, 16, 32, 64) across `round-robin`, `least-queue`, and `prefix-kv-aware` via `X-InferGrid-Policy`.
  3. `burst-autoscale`: Step-function load spike designed to trigger KEDA scale-out and measure scale-out reaction time and recovery latency.
- **Metrics Computed:**
  - TTFT: mean, p50, p95, p99 (ms)
  - TPOT / ITL: mean, p50, p95, p99 (ms/token)
  - End-to-End Latency: p50, p95, p99 (ms)
  - Throughput: requests/sec and output tokens/sec
  - **SLO Goodput:** Percentage and absolute RPS of requests simultaneously meeting configurable SLOs (default: `TTFT <= 500ms` AND `TPOT <= 50ms`).
- **Artifacts Generated:** Raw per-request JSONL, summary JSON, publication-quality Matplotlib PNG charts (1. Throughput vs. p99 TTFT Pareto curve per policy; 2. TTFT CDF comparison; 3. Goodput bar chart across concurrency), and a ready-to-embed Markdown report.

---

### 4.4 Kubernetes, KEDA, Observability & GitOps (`k8s/`, `observability/`, `gitops/`)

- **Kustomize Base (`k8s/base/`):**
  - `vllm` Deployment (pinned image tags, readiness/startup/liveness probes, graceful `terminationGracePeriodSeconds: 60`), headless Service (`clusterIP: None` so EndpointSlices expose every pod IP cleanly), `PodDisruptionBudget` (`minAvailable: 1`).
  - `infergrid-router` Deployment (non-root distroless container, read-only rootfs, minimal `Role`/`RoleBinding` granting `get/list/watch` on `discovery.k8s.io/endpointslices` ONLY in namespace `infergrid`), Service, and ConfigMap.
  - `keda-scaledobject.yaml`: Scales `vllm` Deployment (`minReplicaCount: 2`, `maxReplicaCount: 6` locally / configurable in `gpu-prod`, `pollingInterval: 10`) using Prometheus triggers with `metricType: Value` on `max(vllm:num_requests_waiting)` (threshold `"4"`, engaging at `>= 5` under HPA's 10% tolerance) and `avg(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc)` (threshold `"0.72"`, engaging at `> 0.792`, i.e., ~`0.80` effective under HPA's 10% tolerance), with `stabilizationWindowSeconds: 180` on scale-down.
- **Overlays:**
  - `k8s/overlays/local-kind/`: Patches `vllm` container to `infergrid-simulator:local`, CPU/memory requests suitable for a developer machine, 3 initial replicas, `minReplicaCount: 2`.
  - `k8s/overlays/gpu-prod/`: Real `vllm/vllm-openai` serving `Qwen/Qwen2.5-7B-Instruct-AWQ` by default (on a 24 GB GDDR6 300 GB/s NVIDIA L4, `--gpu-memory-utilization 0.90` caps allocation at ~21.6 GB; minus ~5.5 GB AWQ weights and ~1.5–2.0 GB CUDA/PyTorch activation overhead leaves ~14–14.5 GB for KV-cache blocks; overrideable via Kustomize env patch), flags `--enable-prefix-caching --enable-chunked-prefill --gpu-memory-utilization 0.90`, `nvidia.com/gpu: 1`, `nvidia.com/gpu=present:NoSchedule` toleration, per-node `hostPath` HuggingFace cache (`/var/lib/infergrid/hf-cache`, created by Ansible to avoid multi-node K3s `local-path` RWO PVC deadlocks), and 5-minute `startupProbe` budget for weight loading.
- **Observability (`observability/`):**
  - **Prometheus + Alertmanager:** Scrapes `vllm`, `infergrid-router`, `dcgm-exporter`, and K8s metrics. Five concrete alert rules (`VllmKVCacheSaturation`, `VllmTTFTBreach`, `VllmPreemptionsActive`, `RouterAllBackendsUnhealthy`, `GpuXidErrorDetected`) with `runbook_url` annotations linking directly to `docs/runbooks/`.
  - **Grafana Provisioned Dashboards:**
    - `infergrid-routing-overview.json`: RPS, TTFT/TPOT quantiles, SLO goodput, predicted vs. actual vLLM prefix-cache hit rate, per-replica traffic split, circuit breaker status.
    - `infergrid-gpu-vllm-engine.json`: KV-cache usage %, running/waiting queue depth, preemption rate, DCGM SM utilization, framebuffer VRAM used/free, GPU temperature & power draw.
  - **Tracing (`observability/tracing/`):** OpenTelemetry Collector receiving OTLP from `infergrid-router` and exporting to Jaeger UI.
- **GitOps (`gitops/`):**
  - ArgoCD `root-application.yaml` (App-of-Apps) + `applicationset.yaml` deploying `observability` (sync wave `0`), `keda` (wave `1`), `vllm` + `router` overlay (wave `2`), with automated prune and self-heal enabled.

---

### 4.5 Infrastructure-as-Code (`terraform/` & `ansible/`)

- **Terraform (`terraform/gcp-gpu-cluster/`):**
  - Provisions isolated VPC, subnet, restricted SSH/K8s/Grafana firewall rules (parameterized `operator_cidr`), 1 CPU control-plane VM (`e2-standard-2`, Ubuntu 24.04), and `gpu_worker_count` (default `2`) GPU worker VMs (`g2-standard-4`, 1× NVIDIA L4 24 GB, Spot toggle `use_spot = true` by default for ~65% savings, 100 GB balanced PD for container images + model cache).
  - Outputs `ansible/inventory/gcp.ini` via `local_file` template and prints SSH + kubeconfig helper commands.
  - Designed for clean teardown (`terraform destroy`) right after capturing real GPU benchmarks so GCP credits are strictly conserved.
- **Ansible (`ansible/`):**
  - `roles/base_linux`: Sets sysctl tuning (`net.core.somaxconn=4096`, `net.ipv4.tcp_max_syn_backlog=4096`, `vm.swappiness=1`), disables swap, raises `nofile` limits, configures NTP, and creates `/var/lib/infergrid/hf-cache`.
  - `roles/nvidia_gpu`: Installs headless NVIDIA driver, configures NVIDIA container toolkit repository & package, sets `nvidia` runtime in containerd, enables `nvidia-persistenced`, asserts `nvidia-smi` exits `0`.
  - `roles/dcgm_exporter`: Deploys NVIDIA DCGM Exporter with standard GPU telemetry metrics CSV and verifies `:9400/metrics` scrape.
  - `roles/k3s_cluster`: Installs K3s server on control plane, joins GPU workers with node label `accelerator=nvidia-l4` and taint `nvidia.com/gpu=present:NoSchedule`, installs NVIDIA Kubernetes Device Plugin DaemonSet, and fetches kubeconfig locally.

---

## 5. Comprehensive Documentation & Verification Strategy

### Documentation Deliverables (Explaining Every Decision)
1. **`docs/architecture.md`:** Full system walkthrough, sequence diagrams, data structures, scoring derivation, and trade-offs.
2. **`docs/adr/`:** Five concise ADRs (`ADR-001` Go Router + Python Bench/Sim, `ADR-002` Radix+LRU+KV Scoring vs Consistent Hashing, `ADR-003` KEDA on KV-Cache/Queue vs CPU HPA, `ADR-004` Faithful Simulator for Zero-Cost CI, `ADR-005` Terraform+Ansible+K3s+ArgoCD on Ephemeral GCP L4s).
3. **`docs/components/`:** Dedicated internals guides for `router.md`, `simulator.md`, `benchmark.md`, `observability.md`, and `infrastructure.md`.
4. **`docs/runbooks/`:** Production SRE runbooks wired to Prometheus alert `runbook_url` annotations:
   - `01-gpu-node-onboarding.md`
   - `02-kv-cache-thrashing-and-oom.md`
   - `03-rolling-model-upgrade.md`
   - `04-slo-degradation-triage.md`

### Testing & Verification Matrix
| Layer | Automated Check | Execution Environment |
|---|---|---|
| Go Router | `go test -race -cover ./...` (unit tests for radix/LRU eviction, scoring, circuit breaker, SSE streaming, mock EndpointSlice watcher) | Local + GitHub Actions CI |
| Simulator & Benchmark | `pytest -v` + `ruff check` (KV-cache physics, prefix hit calculation, TTFT/TPOT/goodput math) | Local + GitHub Actions CI |
| Kubernetes / GitOps | `kubectl kustomize` build for both overlays + `kubeconform` schema validation | Local + GitHub Actions CI |
| Terraform | `terraform fmt -check -recursive` + `terraform validate` | Local + GitHub Actions CI |
| Ansible | `ansible-lint` + `ansible-playbook --syntax-check` (via `uvx` / CI) | Local + GitHub Actions CI |
| Local E2E Integration | `scripts/e2e-local.sh` on `kind` (Podman/Docker): deploy stack, verify Prometheus scrape, run policy comparison benchmark, assert `prefix-kv-aware` reduces p99 TTFT vs `round-robin` | Local (`kind`) |
| Real GPU Validation | GCP L4 cluster (`terraform apply` -> `ansible-playbook` -> `gpu-prod` overlay): real vLLM + DCGM + Grafana screenshots + chaos pod-eviction drill | GCP Credits |

### Host Environment Note
The local workstation runs CachyOS with `podman` (`docker` shim), `kind`, `kubectl`, `helm`, `go 1.27`, `python 3.14`, `uv`, and `terraform 1.15`. All local scripts will automatically detect Podman vs. Docker (exporting `KIND_EXPERIMENTAL_PROVIDER=podman` when `docker --version` reports Podman) so every local command works out of the box on both Podman and Docker hosts.
