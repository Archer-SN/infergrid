# InferGrid System Architecture & Design Guide

**InferGrid** is an end-to-end LLMOps and KV-cache-aware LLM inference platform for Kubernetes. It combines a custom Go control-plane router, vLLM GPU inference engines (plus a faithful local vLLM simulator), Prometheus/Grafana/OpenTelemetry observability, KV-cache-driven KEDA autoscaling, and declarative GitOps/IaC provisioning (Terraform + Ansible + K3s + Kustomize + ArgoCD).

This guide explains **how** InferGrid works end to end and **why** each architectural mechanism exists. Specific cross-cutting technology decisions are recorded in the Architecture Decision Records:

- [ADR-001: Go Control-Plane Router and Python Simulator/Benchmark Split](adr/ADR-001-go-router-python-bench-sim.md)
- [ADR-002: Fixed-Stride Block-Prefix Trie, Dynamic-Capacity LRU, and Composite KV Scoring](adr/ADR-002-radix-lru-kv-scoring.md)
- [ADR-003: KEDA Autoscaling on vLLM KV-Cache and Waiting Queue vs. CPU HPA](adr/ADR-003-keda-kv-queue-autoscaling.md)
- [ADR-004: Faithful vLLM Simulator for Zero-Cost Deterministic CI and Local Verification](adr/ADR-004-faithful-vllm-simulator.md)
- [ADR-005: Ephemeral GCP L4 Provisioning with Terraform, Ansible, K3s, and ArgoCD](adr/ADR-005-gcp-l4-k3s-gitops.md)

---

## 1. Architectural Motivation: Why LLM Routing Differs from Stateless Web Load Balancing

Traditional Layer-4 and Layer-7 load balancers (such as Kubernetes `ClusterIP` Services, round-robin proxies, or CPU-based HPA loops) assume that every backend replica is stateless and that compute cost scales modestly with request count. Autoregressive LLM inference violates both assumptions:

1. **Two Distinct Compute Regimes (Prefill vs. Decode):**
   - **Prefill** processes the entire input prompt in parallel to populate the Key-Value (KV) attention cache across all transformer layers. Prefill is **compute-bound** (Tensor Core FLOPs) and directly determines **Time-To-First-Token (TTFT)**.
   - **Decode** generates output tokens sequentially, reading the entire model weights and active KV cache from GPU VRAM (300 GB/s GDDR6 on NVIDIA L4, or HBM on datacenter A100/H100 GPUs) on every step. Decode is **memory-bandwidth-bound** and governs **Time-Per-Output-Token (TPOT / ITL)**.
2. **Stateful Prefix Locality (Automatic Prefix Caching):**
   - Real-world LLM traffic — multi-turn agents, Retrieval-Augmented Generation (RAG), coding assistants, and tool-calling pipelines — reuses long system prompts and shared context prefixes (often 1,500–3,000+ tokens) across successive requests.
   - vLLM's Automatic Prefix Caching (APC) hashes fixed 16-token PagedAttention blocks so that subsequent requests sharing an identical leading prefix reuse cached KV tensors and skip prefill compute for those tokens.
   - Because each vLLM replica maintains its own local GPU VRAM KV cache independently, scattering shared-prefix requests across $N$ replicas via round-robin fragments the effective cache by a factor of $N$ (an $O(1/N)$ hit rate and $N\times$ redundant VRAM consumption for hot prefixes).
3. **Hard GPU VRAM Cliffs and Preemption Cascades:**
   - Conversely, pinning all traffic for a popular prefix to one replica via pure consistent hashing creates hotspots. Once a replica's KV-cache utilization approaches 100%, vLLM can no longer allocate decode blocks and must **preempt** (swap to CPU RAM or recompute) active sequences, causing catastrophic TTFT and TPOT tail-latency spikes even while sibling GPUs sit idle.
4. **Invisible Host-CPU Bottlenecks:**
   - A vLLM pod can have 98% GPU KV-cache utilization and dozens of queued prompts while host CPU sits under 25%, rendering standard Kubernetes CPU/memory Horizontal Pod Autoscalers blind to inference saturation.

InferGrid solves these four problems jointly by pairing **prefix-aware routing** with **real-time GPU KV-cache backpressure** and **inference-native autoscaling**, without modifying upstream vLLM internals.

---

## 2. End-to-End System Architecture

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

### Architectural Separation of Planes

- **Inference Data Plane (`router/internal/proxy`, `vllm` / `simulator`):** Streams OpenAI-compatible HTTP and Server-Sent Events (SSE) payloads directly from client to selected vLLM pod IP (bypassing `kube-proxy` via a headless Service `clusterIP: None`) with zero artificial chunk buffering.
- **Routing Control Plane (`router/internal/discovery`, `metrics`, `prefix`, `scheduler`):** Runs asynchronously inside the single Go router binary. Watches Kubernetes `EndpointSlice` updates, scrapes per-replica `/metrics` every `500ms`, tracks per-replica prefix residency in an in-memory fixed-stride block-prefix trie + dynamic LRU, and scores candidate replicas in microseconds.
- **Observability & Autoscaling Control Loop (`observability/`, `k8s/base/keda-scaledobject.yaml`):** Aggregates router, vLLM, and NVIDIA DCGM metrics in Prometheus, drives Grafana dashboards and Alertmanager runbooks, traces per-request spans to Jaeger via OpenTelemetry, and scales the `vllm` Deployment via KEDA.
- **Infrastructure & GitOps Provisioning Plane (`terraform/`, `ansible/`, `gitops/`):** Provisions ephemeral GCP L4 GPU nodes, configures bare-metal Linux/NVIDIA/DCGM/K3s idempotently, and reconciles cluster manifests via ArgoCD sync waves (`0`: observability, `1`: KEDA, `2`: vLLM + router).

---

## 3. Step-by-Step Request Lifecycle

The sequence diagram below traces a single streaming inference request alongside the continuous background control loops that keep routing state fresh.

```mermaid
sequenceDiagram
    participant C as Client / Benchmark
    participant P as Proxy & Circuit Breaker
    participant T as Chunker & Prefix Tracker
    participant S as Scheduler & Metrics Store
    participant V as Selected vLLM Replica
    participant O as Prometheus / OTel

    Note over S,V: Background loop: 500ms /metrics scrape + EndpointSlice watch
    S-->>T: OnUpdate: ApplyKVPressure(replica, usage) if usage >= 0.85

    C->>P: POST /v1/chat/completions (X-InferGrid-Policy)
    P->>O: Start root span infergrid.request
    P->>T: Extract canonical prefix (<= 64 KiB) & 64-byte chained FNV-1a blocks
    T-->>P: []uint64 block hashes
    P->>S: Select(policy, healthyCandidates, blocks)
    S->>T: MatchRatios(blocks, candidates)
    T-->>S: map[replicaID]prefixMatchRatio
    S-->>P: Decision(endpoint, score, ratio, Release) + atomic InFlight++
    P->>O: Record infergrid.route span + infergrid_router_routing_decision_seconds{policy}

    P->>V: Forward verbatim body bytes + headers
    alt Pre-first-byte dial error or 502/503
        P->>P: Mark breaker failure & release InFlight
        P->>S: Re-select next best healthy replica (max 1 retry)
        P->>V: Retry request
    end

    V-->>P: HTTP 200 text/event-stream (SSE chunks)
    P-->>C: Headers (X-InferGrid-Replica, X-InferGrid-Policy, X-InferGrid-Prefix-Match)
    loop Every SSE chunk
        V-->>P: data: {"choices":[{"delta":{"content":"..."}}]}
        P-->>C: Immediate http.Flusher write (zero buffering)
        P->>P: Passively count non-empty content token chunks
        opt First non-empty content token
            P->>O: Record TTFT histogram + OTel event first_token_received
        end
    end

    P->>T: Record(replicaID, blocks) on success
    P->>S: Decision.Release() (idempotent InFlight--)
    P->>O: Record approximate TPOT, E2E latency, infergrid_router_requests_total, close spans
```

### Stage 1: Ingress, Validation, and Verbatim Body Preservation (`router/internal/proxy`)

1. The client sends `POST /v1/chat/completions`, `POST /v1/completions`, or `GET /v1/models` to the router (`:8080`), optionally overriding the routing policy via `X-InferGrid-Policy: round-robin | least-queue | prefix-kv-aware`.
2. If an unrecognized `X-InferGrid-Policy` value is supplied, the router fails fast with HTTP `400 Bad Request` and an OpenAI-compatible JSON error listing all valid policies.
3. The handler reads the request body up to `MaxBodyBytes` (`4 MiB` default) and **preserves the exact original raw byte slice** for upstream forwarding. Because `router/internal/prefix` only parses a minimal subset of fields (`model`, `messages`, `prompt`) for prefix hashing, forwarding the untouched bytes preserves all unmodeled OpenAI and vLLM extension parameters (`tools`, `response_format`, `guided_json`, `repetition_penalty`, etc.) and eliminates JSON re-marshaling CPU and allocation overhead.

### Stage 2: Prompt Canonicalization & 64-Byte Chained FNV-1a Chunking (`router/internal/prefix`)

1. From the read-only body slice, `chunker.go` performs a minimal JSON parse of `model` plus either `messages` (concatenating `role` and string or content-part text) or `prompt`, capping extraction at `MaxPrefixBytes` (`65536` bytes / 64 KiB).
2. The canonicalized byte buffer is sliced into fixed `BlockSizeBytes` (`64`-byte) chunks. Because English and code BPE tokenizers average roughly 4 bytes per token, 64 bytes closely approximates vLLM's default **16-token Automatic Prefix Caching block boundary** without embedding a model-specific Rust/Python tokenizer in the Go hot path.
3. Each chunk $i$ is hashed with **chained 64-bit FNV-1a** (`hash/fnv.New64a`):

$$h(0) = \text{FNV1a}_{64}(\text{block}_0), \qquad h(i) = \text{FNV1a}_{64}\!\left(h(i-1) \;\|\; \text{block}_i\right)$$

**Why chained hashing is mandatory:** In causal transformer self-attention, the Key and Value tensors computed at block $i$ depend on every preceding token in blocks $0 \dots i-1$. Identical text in block $i$ preceded by a different system prompt yields completely different KV tensors and cannot reuse cached KV blocks. Chaining $h(i-1)$ into $h(i)$ guarantees that block key equality implies full prefix equality from byte 0 — matching vLLM's own APC block-hash semantics.

### Stage 3: Fixed-Stride Block-Prefix Trie & Per-Replica Dynamic-Capacity LRU Lookup (`router/internal/prefix`)

1. The router maintains an in-memory **fixed-stride block-prefix trie** (`trieNode` storing `children map[uint64]*trieNode`, `parent *trieNode`, `key uint64`, and `replicas map[string]struct{}`) protected by a `sync.RWMutex`. Because every edge stores exactly one fixed 64-byte block hash key (without variable-length path compression), lookups, insertions, and upward leaf pruning remain simple, predictable, and strictly $O(\text{len}(\text{blocks}))$.
2. Each replica also owns a doubly-linked LRU (`container/list`) plus an $O(1)$ node index map (`map[*trieNode]*list.Element`), capped at `MaxBlocksPerReplica` — defaulting to `4096` blocks (~65K tokens at 16 tokens/block) for local development and simulator runs, and configurable upward (e.g., `16384` blocks, ~262K tokens) in `gpu-prod` to reflect an NVIDIA L4's ~14–14.5 GB KV-cache pool.
3. `MatchRatios(blocks, candidates)` walks at most `len(blocks)` hops down the trie (at most $65536 / 64 = 1024$ hops, executing in single-digit microseconds) and computes, for every candidate replica $r$, the longest contiguous matched prefix ratio:

$$\text{PrefixMatchRatio}(r) = \frac{\text{LongestContiguousMatchedBlocks}(r)}{\text{len}(\text{blocks})} \in [0.0, 1.0]$$

4. **Idempotent Dynamic-Capacity Pressure Clamping:** Because the router tracks a *shadow model* of each vLLM pod's GPU KV cache, a static LRU would eventually overestimate cache hits once vLLM starts evicting cold blocks under VRAM pressure. Whenever the background metrics scraper observes live `vllm:kv_cache_usage_perc` (or V0 fallback `vllm:gpu_cache_usage_perc`) utilization $u \ge 0.85$ (`EvictionPressureThreshold`), its `OnUpdate` callback invokes `ApplyKVPressure(replicaID, u)`, which clamps the replica's shadow LRU capacity **idempotently** to:

$$\text{target} = \left\lfloor \left(1.0 - (u - 0.80)\right) \cdot \text{MaxBlocksPerReplica} \right\rfloor$$

   and evicts oldest entries **only while** $\text{len}(\text{lru}) > \text{target}$, removing `replicaID` from those trie nodes and pruning empty leaf nodes upward immediately. Using an absolute target clamp rather than evicting a fraction on every poll prevents geometric cache drain across repeated 500 ms scrapes at steady pressure, while keeping total trie memory strictly bounded at $O(R \times \text{MaxBlocksPerReplica})$.
5. **Topology Cleanup:** Whenever `discovery.Provider` reports that a replica disappeared from the `EndpointSlice`, `RemoveReplica(replicaID)` purges all trie references and frees that replica's LRU immediately.

### Stage 4: Live Scoring & Anti-Herding Selection (`router/internal/metrics`, `router/internal/scheduler`)

1. The discovery layer supplies ready endpoints matching `Conditions.Ready == true`, `Serving != false`, and `Terminating != true` (excluding any endpoint where `Ready` is `false` or `nil`). The proxy filters out any replica whose per-replica circuit breaker is currently `Open`.
2. The scheduler fetches the latest scraped metrics snapshot for each healthy candidate — updated every `500ms` (timeout `400ms`) by one background goroutine per replica scraping `vllm:kv_cache_usage_perc` (primary vLLM V1 v0.8+ metric, falling back to V0 alias `vllm:gpu_cache_usage_perc`), `vllm:num_requests_running`, `vllm:num_requests_waiting`, and optional prefix-cache counters (`vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`) — and evaluates the active policy (`round-robin`, `least-queue`, or `prefix-kv-aware`).
3. Immediately upon selecting a winner, the scheduler increments an atomic per-replica `InFlight(r)` counter and returns a `Decision` carrying an idempotent `sync.Once`-guarded `Release()` closure. This guarantees that concurrent bursts arriving within the same 500 ms scrape window immediately observe the rising in-flight load.

### Stage 5: Unbuffered (Zero-Buffering) SSE Streaming, Passive TTFT/TPOT Telemetry & Trie Update (`router/internal/proxy`, `router/internal/telemetry`)

1. The proxy forwards the untouched request body to the selected replica's direct pod IP using pooled HTTP/1.1 connections (`DialTimeout = 3s`, `ResponseHeaderTimeout = 120s`). If upstream headers are not received before `ResponseHeaderTimeout` expires, the proxy returns an OpenAI-compatible `504 Gateway Timeout` JSON error.
2. Before writing the response body, the proxy attaches observability headers — `X-InferGrid-Replica`, `X-InferGrid-Policy`, and `X-InferGrid-Prefix-Match` — enabling transparent policy auditing via `curl -i` and automated benchmark attribution.
3. For `text/event-stream` responses, the proxy performs **unbuffered (zero-buffering) SSE streaming**: response lines pass through userspace for passive TTFT/TPOT observation, and the proxy writes and calls `http.Flusher.Flush()` on **every chunk**, ensuring zero artificial proxy buffering latency.
4. While streaming, the proxy passively inspects `data: {...}` lines for non-empty `delta.content` (chat completions) or `text` (completions) fields without buffering the stream. On the first content token, it records TTFT (`infergrid_router_ttft_seconds{policy, replica}`) and emits the OpenTelemetry span event `first_token_received` (with TTFT in ms) on `infergrid.upstream_stream`. For every subsequent non-empty content chunk, it increments a per-stream token-chunk counter; upon stream completion, it computes approximate Time-Per-Output-Token (TPOT) from the post-TTFT duration and observed token-chunk count, records TPOT (`infergrid_router_tpot_seconds{policy, replica}`) alongside `infergrid_router_e2e_latency_seconds{policy, replica}` in Prometheus histograms and `infergrid.upstream_stream` OpenTelemetry span attributes, increments `infergrid_router_requests_total{policy, replica, status_code}`, records the prefix blocks into `prefix.Tracker` for the winning replica (on HTTP 2xx), and invokes `Decision.Release()`.

### Stage 6: Closed-Loop Observability, Alerting & KEDA Autoscaling

1. Prometheus scrapes `infergrid-router` (`:9090/metrics`), every `vllm` pod (`:8000/metrics`), and `dcgm-exporter` (`:9400/metrics` in `gpu-prod`) on a 5–10 s scrape interval.
2. Grafana dashboards visualize routing decisions, predicted vs. actual vLLM prefix-cache hit rates (`vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total`), TTFT/TPOT quantiles, SLO goodput, KV-cache utilization, preemptions, and GPU SM/VRAM/power telemetry.
3. KEDA (`pollingInterval: 10`) queries Prometheus using **`metricType: Value`** (required so Kubernetes HPA evaluates pre-aggregated cluster scalars directly rather than dividing by `currentReplicas` under KEDA's default `AverageValue`) on `max(vllm:num_requests_waiting)` (threshold `"4"`, engaging at `>= 5` waiting requests under HPA's 10% tolerance) and `avg(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc)` (threshold `"0.72"`, engaging at `> 0.792`, i.e., ~`0.80` effective utilization under HPA's `[0.90, 1.10]` tolerance band) to scale the `vllm` Deployment between `minReplicaCount: 2` and `maxReplicaCount: 6` (configurable in `gpu-prod`), with a `180s` scale-down stabilization window.
4. As Kubernetes brings new pods online or terminates scaled-down pods, the `EndpointSlice` informer notifies the router automatically, closing the loop with zero manual intervention or router restarts.

---

## 4. Mathematical Derivation & Intuition: Composite KV-Aware Scoring

For every healthy, non-circuit-broken candidate replica $r$, the `prefix-kv-aware` scheduler computes:

$$\text{EffectiveQueue}(r) = \text{Running}(r) + \text{Waiting}(r) + \text{LocalInFlightDelta}(r)$$

$$\text{Score}(r) = w_p \cdot \text{PrefixMatchRatio}(r) - w_k \cdot \text{KVCacheUtil}(r) - w_q \cdot \min\!\left(1.0,\; \frac{\text{EffectiveQueue}(r)}{Q_{\text{norm}}}\right) - \text{Penalty}(r)$$

where the composite penalty combines quadratic KV saturation shedding and scrape staleness:

$$\text{Penalty}(r) = \text{Penalty}_{\text{sat}}(r) + \text{Penalty}_{\text{stale}}(r)$$

$$\text{Penalty}_{\text{sat}}(r) = \begin{cases} 0 & \text{if } \text{KVCacheUtil}(r) \le \theta_{\text{sat}} \\ \alpha_{\text{sat}} \cdot \left(\dfrac{\text{KVCacheUtil}(r) - \theta_{\text{sat}}}{1.0 - \theta_{\text{sat}}}\right)^2 & \text{if } \text{KVCacheUtil}(r) > \theta_{\text{sat}} \end{cases}$$

$$\text{Penalty}_{\text{stale}}(r) = \begin{cases} 0.75 & \text{if } \text{ConsecutiveScrapeFailures}(r) \ge 3 \\ 0 & \text{otherwise} \end{cases}$$

Each live telemetry input maps directly to a scraped vLLM Prometheus metric (`router/internal/metrics`):

- $\text{Running}(r)$ <- `vllm:num_requests_running`
- $\text{Waiting}(r)$ <- `vllm:num_requests_waiting`
- $\text{KVCacheUtil}(r)$ <- `vllm:kv_cache_usage_perc` (primary vLLM V1 metric, falling back to V0 alias `vllm:gpu_cache_usage_perc`)

### Default Parameters and Physical Meaning

| Parameter | Config Key | Default | Physical Role |
|---|---|---|---|
| $w_p$ | `scoring.prefix_weight` | `1.0` | Maximum reward for a 100% prefix hit (full prefill compute avoidance). Sets the reference scale of the score function. |
| $w_k$ | `scoring.kv_weight` | `0.65` | Linear cost of GPU KV-cache utilization in `[0, 1]`. Encourages spreading cold traffic onto cooler GPUs while still allowing warm prefixes to dominate at moderate load. |
| $w_q$ | `scoring.queue_weight` | `0.50` | Cost of normalized queue concurrency. Discourages piling requests onto a replica experiencing decode batch contention or prefill queueing. |
| $Q_{\text{norm}}$ | `scoring.queue_norm` | `16.0` | Concurrency saturation scale (running + waiting + local delta) at which queue pressure reaches its maximum linear penalty of `0.50`. |
| $\theta_{\text{sat}}$ | `scoring.kv_saturation_threshold` | `0.90` | Utilization knee above which vLLM approaches block exhaustion and preemption risk. |
| $\alpha_{\text{sat}}$ | `scoring.saturation_penalty` | `2.0` | Coefficient of the quadratic saturation barrier; exceeds $w_p = 1.0$ near `0.971` utilization so memory safety overrides prefix affinity. |
| $\text{Penalty}_{\text{stale}}$ | `scoring.stale_penalty` | `0.75` | Penalty applied when a replica misses `StaleThreshold = 3` consecutive 500 ms scrapes (1.5 s without fresh metrics). |

### Why Each Term Is Shaped This Way (Operating Regimes)

#### 1. Normal Load: Warm Prefix Wins Without Starving Load Balance
Suppose Replica A holds 90% of a tenant's 2,000-token system prompt (`PrefixMatchRatio = 0.90`) at moderate utilization (`KVCacheUtil = 0.45`, `EffectiveQueue = 4`), while cold Replica B has `PrefixMatchRatio = 0.0`, `KVCacheUtil = 0.20`, `EffectiveQueue = 2`:

- $\text{Score}(A) = 1.0(0.90) - 0.65(0.45) - 0.50(4/16) = 0.90 - 0.2925 - 0.125 = +0.4825$
- $\text{Score}(B) = 1.0(0.00) - 0.65(0.20) - 0.50(2/16) = -0.13 - 0.0625 = -0.1925$

Replica A wins by `+0.675`, eliminating ~90% of prefill FLOPs. Notice that for two **cold** replicas (`PrefixMatchRatio = 0` on both), the formula gracefully reduces to a combined least-KV + least-queue balancer, naturally steering fresh tenants onto the least-loaded GPU.

#### 2. Why the Saturation Penalty Above 0.90 Is *Quadratic* (Not Linear or a Hard Cutoff)
Near 90–100% KV utilization, queueing and preemption risk increase nonlinearly: a single long output generation or new prompt batch can exhaust the remaining 10% of physical KV blocks and trigger vLLM sequence preemption (discarding active KV tensors and recomputing them from scratch).

Evaluating $\text{Penalty}_{\text{sat}}(u) = 2.0 \cdot \left(\frac{u - 0.90}{0.10}\right)^2$:

| $\text{KVCacheUtil}$ ($u$) | $\text{Penalty}_{\text{sat}}(u)$ | Routing Behavior |
|---|---|---|
| `0.90` | `0.00` | Threshold knee — zero discontinuity in score derivative. |
| `0.92` | `0.08` | Mild nudge; full prefix hits stay pinned, weak partial hits begin migrating. |
| `0.95` | `0.50` | Strong shedding; only high-ratio prefix hits still prefer this replica over a busy peer. |
| `0.971` | `1.01` | Barrier exceeds $w_p = 1.0$; even a 100% prefix hit yields to a moderately loaded cooler peer. |
| `0.98` | `1.28` | Aggressive shedding: Replica A (`Prefix=1.0`, `KV=0.98`, `Q=10`) scores `-1.23`, losing decisively to cold Replica B (`KV=0.30`, `Q=2`, score `-0.26`). |
| `1.00` | `2.00` | Hard backpressure; traffic routes elsewhere unless every replica in the cluster is equally saturated. |

A **linear** penalty cannot stay quiet at `0.85` while overpowering $w_p = 1.0$ by `0.98`. A **binary hard cutoff** (e.g., excluding replicas above `0.90`) causes abrupt flapping around `0.90` and fails unnecessarily when *all* replicas sit at `0.91`. The smooth quadratic barrier avoids both failure modes and pairs cleanly with KEDA's ~`0.80` effective scale-out trigger (`threshold: "0.72"` under HPA's 10% tolerance) and the trie's `0.85` pressure-clamping threshold.

#### 3. Local In-Flight Anti-Herding Accounting (`LocalInFlightDelta`)
Prometheus scraping runs every `500ms`. If a burst of 16 requests arrives within 5 ms right after a scrape reported `Running = 0, Waiting = 0` on Replica A, a purely scrape-driven scorer would assign all 16 requests to Replica A before the next scrape reflects any load change (the **scrape-interval herding** pathology).

InferGrid avoids this by maintaining an atomic `InFlight(r)` counter incremented synchronously inside `Scheduler.Select()` and decremented on stream completion via `Decision.Release()`. Because the router knows how many requests it has already dispatched since the last scrape — and counts `LocalInFlightDelta(r)` in `EffectiveQueue(r)` for both `least-queue` and `prefix-kv-aware` — every request inside a burst immediately sees the updated concurrency and spreads smoothly across replicas.

#### 4. Staleness Penalty (`0.75`) and Deterministic Tie-Breaking
- If a replica stops answering `/metrics` (due to event-loop starvation, network blip, or wedged GPU process), its last scraped values freeze at potentially optimistic low numbers. After `StaleThreshold = 3` missed scrapes (`1.5s`), marking the snapshot `Stale = true` deducts `0.75` from its score, biasing traffic toward healthy, observable peers while still allowing fallback if no fresh replicas exist.
- When multiple replicas achieve identical scores (e.g., cold start with 0% prefix match and 0% KV utilization), the scheduler breaks ties first by **lowest `InFlight`** and then **uniformly at random** among exact ties, preventing systematic index-0 skew.

---

## 5. Component Boundaries & Interfaces

Every InferGrid subsystem communicates across narrow, explicit boundaries so internals can evolve or swap implementations (e.g., `local-kind` simulator vs. `gpu-prod` vLLM) without cascading changes.

| Subsystem | Location | Inputs | Outputs | Dependencies |
|---|---|---|---|---|
| **Config Loader** | `router/internal/config` | YAML file path, `INFERGRID_*` / `OTEL_*` env vars | Validated immutable `Config` struct | `gopkg.in/yaml.v3` |
| **Backend Discovery** | `router/internal/discovery` | K8s `EndpointSlice` watch (`vllm-headless`) or static URL list | Coalesced `[]Endpoint` snapshots via `Subscribe()` & `Endpoints()` | `k8s.io/client-go` (`SharedInformer`) |
| **vLLM Metrics Scraper** | `router/internal/metrics` | Endpoint snapshots; HTTP `GET /metrics` (500 ms interval) | `Store.Get(id) -> Snapshot`; `OnUpdate` hook for pressure eviction | `prometheus/common/expfmt`, `discovery` |
| **Prefix Chunker & Tracker** | `router/internal/prefix` | Read-only prompt bytes (`<= 64 KiB`), `Record`, `ApplyKVPressure`, `RemoveReplica` | Chained `[]uint64` hashes; `MatchRatios` in `[0, 1]` | Go stdlib (`hash/fnv`, `container/list`) |
| **Multi-Policy Scheduler** | `router/internal/scheduler` | Policy name, healthy `[]Endpoint`, prefix blocks, `metrics.Store`, `*prefix.Tracker` | `Decision` (winning `Endpoint`, score, predicted ratio, `Release()`) | `config`, `discovery`, `metrics`, `prefix` |
| **SSE Proxy & Circuit Breaker** | `router/internal/proxy` | OpenAI HTTP requests, `X-InferGrid-Policy`, `SIGTERM` shutdown | Unbuffered (zero-buffering) SSE stream, observability headers, `/healthz`, `/readyz` | `scheduler`, `prefix`, `telemetry` |
| **Router Telemetry** | `router/internal/telemetry` | Routing decisions, TTFT, passive token-chunk TPOT, E2E timings, breaker state, OTLP endpoint | `:9090/metrics` (`infergrid_router_*` histograms/counters/gauges), OTLP spans/events/attributes (`infergrid.*`) | `prometheus/client_golang`, OpenTelemetry Go SDK |
| **Faithful vLLM Simulator** | `simulator/src/infergrid_sim` | OpenAI HTTP/SSE requests, `SIM_*` physics & chaos env vars | Realistic SSE token streams + exact `vllm:*` `/metrics` | Python 3.12+, `FastAPI`, `uvicorn`, `prometheus_client` |
| **Benchmark & Pareto Suite** | `benchmark/src/infergrid_bench` | Target URL, policy list, concurrency/RPS & shared-prefix params | `raw.jsonl`, `summary.json`, `report.md`, 3 Matplotlib PNGs | Python 3.12+, `httpx`, `pydantic`, `matplotlib` |
| **K8s Manifests & KEDA** | `k8s/base/`, `k8s/overlays/` | Kustomize overlays (`local-kind`, `gpu-prod`), Prometheus queries | Deployments, headless Service, RBAC, PDB, KEDA `ScaledObject` | Kubernetes, KEDA operator |
| **Observability Stack** | `observability/` | `/metrics` scrapes (router, vLLM, DCGM), OTLP spans | Alertmanager rules (5 alerts), 2 Grafana dashboards, Jaeger traces | Prometheus, Grafana, OTel Collector, Jaeger |
| **GitOps Controller** | `gitops/` | Git repository state (`main`) | Ordered cluster sync (Wave 0: obs, Wave 1: KEDA, Wave 2: inference) | ArgoCD App-of-Apps & ApplicationSet |
| **Cloud & Node Provisioning** | `terraform/`, `ansible/` | GCP project/region, `gpu_worker_count`, `use_spot`, `operator_cidr` | VPC, L4 Spot VMs, NVIDIA driver, DCGM, K3s cluster + kubeconfig | Terraform, GCP Compute Engine, Ansible |

---

## 6. Failure-Mode & Mitigation Matrix

Production inference systems fail in subtle, partial ways — slow scrapes, mid-generation drops, memory hotspots, and Spot preemptions. The table below maps each failure mode to its detection signal, automated mitigation, and blast-radius boundary.

| Failure Mode | Symptom / Detection Signal | Automated InferGrid Response | Residual Impact & Operator Runbook |
|---|---|---|---|
| **Stale or Missed Metrics Scrapes** | Scrape timeout (`400ms`) or HTTP error for `StaleThreshold = 3` consecutive intervals (`1.5s`) | `metrics.Snapshot.Stale` flips to `true`; scheduler adds `0.75` penalty so fresh peers absorb traffic. Bounded HTTP client timeout prevents scraper goroutine leaks. | Replica remains usable as last resort if all replicas go stale; recovers automatically on first successful scrape. |
| **Single Replica OOM, Crash, or HTTP 500** | 3 consecutive dial failures or upstream `5xx` responses | Per-replica circuit breaker transitions `Closed -> Open`, ejecting the pod from scheduling immediately. Exponential backoff (`2s` up to `30s`) transitions to `HalfOpen` for 1 probe request. K8s readiness probe concurrently removes the pod from `EndpointSlice`. | Zero traffic sent to broken pod after 3 errors; see [02-kv-cache-thrashing-and-oom.md](runbooks/02-kv-cache-thrashing-and-oom.md). |
| **Pre-First-Byte Failure, Header Timeout vs. Mid-Stream SSE Drop** | Connection reset / `502` / `503` before headers, `ResponseHeaderTimeout` (`120s`) expiry, or upstream disconnect after chunks flushed | **Pre-first-byte:** Proxy transparently retries **once** onto the next highest-scoring healthy replica on dial error or `502`/`503`, returning `200 OK` seamlessly; if upstream headers exceed `ResponseHeaderTimeout`, proxy returns an OpenAI-compatible `504 Gateway Timeout`. **Mid-stream:** Proxy **never retries** (retrying mid-generation would duplicate or corrupt tokens already rendered by the client); it closes the stream cleanly, releases `InFlight`, and increments circuit-breaker failures. | Pre-first-byte transient faults are hidden from callers; header stalls fail deterministically with `504`; mid-stream drops fail cleanly with intact token boundaries for client-level retry. |
| **Popular-Prefix Hotspot (Zipfian Tenant Surge)** | One replica's `vllm:kv_cache_usage_perc` (V0 alias `vllm:gpu_cache_usage_perc`) rises past `0.85` -> `0.90+` while siblings stay cool | Layered defense: (1) At `> 0.792` (~`0.80` effective) fleet avg KV or `>= 5` max waiting requests, KEDA (`metricType: Value`) scales out replicas; (2) at `>= 0.85`, router idempotently clamps shadow LRU target capacity to prevent phantom hits; (3) above `0.90`, quadratic saturation penalty sheds excess traffic to cooler replicas, which warm their own copy of the hot prefix. | Brief cold-prefill penalty on spilled requests instead of cluster-wide KV preemption cascade. |
| **Cold-Start Model Weight Load (30–90 s)** | New `gpu-prod` vLLM pod downloading/loading ~5.5 GB `Qwen2.5-7B-Instruct-AWQ` + CUDA graph capture | `startupProbe` grants a 5-minute boot window so `livenessProbe` does not kill loading pods. `EndpointSlice` keeps pod unready until `/health` passes; router never routes to unready pods. Per-node `hostPath` HuggingFace cache (`/var/lib/infergrid/hf-cache`, created by Ansible) avoids repeated network downloads without multi-node RWO PVC deadlocks; KEDA `stabilizationWindowSeconds: 180` avoids tearing down warm pods prematurely. | Scale-out takes 30–90 s to serve traffic; mitigated by starting scale-out early at ~`0.80` effective KV utilization. |
| **Pod Eviction, Rolling Upgrade, or GCP Spot Preemption** | K8s marks endpoint `Terminating == true` (30 s Spot notice / `terminationGracePeriodSeconds: 60`) | `EndpointSliceProvider` filters out `Terminating == true` pods immediately, notifying `metrics.Scraper` (cancels poll goroutine) and `prefix.Tracker` (`RemoveReplica` purges trie/LRU). `PodDisruptionBudget` (`minAvailable: 1`) prevents voluntary full-fleet drains; in-flight SSE streams drain gracefully. On router `SIGTERM`, `/readyz` flips to `503` and active streams drain up to `ShutdownTimeout = 30s`. | Minimal client disruption; active streams finish within grace window while new traffic shifts immediately to surviving replicas. |
| **Total Backend Outage (Zero Healthy Replicas)** | All endpoints removed or all circuit breakers `Open` | Scheduler returns `ErrNoHealthyBackends`; proxy responds immediately with OpenAI-compatible `503 Service Unavailable`; `/readyz` returns `503`; Prometheus alert `RouterAllBackendsUnhealthy` fires. | Fast fail instead of hanging client connections; see [04-slo-degradation-triage.md](runbooks/04-slo-degradation-triage.md). |
| **GPU Hardware Fault (NVIDIA XID Error)** | `DCGM_FI_DEV_XID_ERRORS > 0` scraped from `dcgm-exporter` | Alertmanager fires `GpuXidErrorDetected`; if vLLM crashes or stops passing readiness probes, `EndpointSlice` and circuit breaker isolate the faulty GPU node automatically. | Requires node cordon/drain and GPU reset/replacement; see [01-gpu-node-onboarding.md](runbooks/01-gpu-node-onboarding.md). |

---

## 7. Security & Operational Posture

- **Least-Privilege Kubernetes RBAC:** `infergrid-router` binds a namespace-scoped `Role` (never a `ClusterRole`) granting only `get`, `list`, and `watch` on `discovery.k8s.io/endpointslices` inside namespace `infergrid`.
- **Hardened Router Container:** Static `CGO_ENABLED=0` binary on `gcr.io/distroless/static-debian12:nonroot`, read-only root filesystem, no shell or package manager, separate serving (`:8080`) and Prometheus metrics (`:9090`) listeners.
- **Network Isolation on GCP:** Terraform firewall rules restrict SSH, K3s API, and Grafana ingress strictly to an explicit `operator_cidr` variable; GPU worker nodes carry the `nvidia.com/gpu=present:NoSchedule` taint so CPU-only system pods never consume GPU node capacity.
- **Deterministic Environment Parity:** Both `k8s/overlays/local-kind` and `k8s/overlays/gpu-prod` inherit from the exact same `k8s/base` manifests, ensuring that RBAC, headless Service discovery, KEDA triggers, Prometheus alerts, and router configuration are exercised end to end before spending cloud GPU budget.
