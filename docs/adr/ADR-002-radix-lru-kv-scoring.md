# ADR-002: Fixed-Stride Block-Prefix Trie, Dynamic-Capacity LRU, and Composite KV Scoring

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

In multi-replica vLLM deployments serving shared-prefix workloads (multi-turn conversational agents, RAG systems with recurring document chunks, and shared system prompts), up to 60–90% of input tokens overlap across requests. vLLM's Automatic Prefix Caching (APC) reuses cached KV blocks for matching 16-token prefixes, dramatically reducing compute-bound prefill time and Time-To-First-Token (TTFT).

However, KV caches live exclusively inside each replica's local GPU VRAM (e.g., 24 GB GDDR6 on NVIDIA L4 or HBM on datacenter A100/H100 GPUs). The router must solve two competing objectives simultaneously:

1. **Maximize KV-cache prefix locality** so requests land on a replica that already holds the longest contiguous matching prefix.
2. **Prevent GPU VRAM exhaustion and KV-cache preemptions** so hot prefixes or traffic bursts never overload one replica while sibling GPUs have spare capacity.

Because InferGrid must work with unmodified upstream `vllm/vllm-openai` containers, the router cannot inspect vLLM's internal GPU block table directly and must maintain an accurate, memory-bounded shadow model informed by live Prometheus telemetry.

## Decision

Implement a three-part KV-aware routing architecture across `router/internal/prefix` and `router/internal/scheduler`:

1. **64-Byte Chained FNV-1a Block Chunking (`prefix/chunker.go`):**
   - Extract canonicalized prompt text (`model` + `messages` or `prompt`) up to `MaxPrefixBytes = 65536` (64 KiB) without altering the forwarded JSON body.
   - Slice into `BlockSizeBytes = 64` chunks (approximating vLLM's 16-token APC blocks at ~4 bytes/token) and compute chained 64-bit FNV-1a hashes: $h(i) = \text{FNV1a}_{64}(h(i-1) \;\|\; \text{block}_i)$.
2. **Fixed-Stride Block-Prefix Trie + Per-Replica Dynamic-Capacity LRU (`prefix/tracker.go`):**
   - Index prefix block sequences in a `sync.RWMutex`-guarded **fixed-stride block-prefix trie** where each edge stores one 64-byte block key (without path compression) and each node tracks the set of `replicaID`s caching that prefix path.
   - Pair the trie with a per-replica doubly-linked LRU (`container/list`) capped at `MaxBlocksPerReplica` — defaulting to `4096` blocks (~65K tokens at 16 tokens/block) for local development/simulator runs and configurable upward (e.g., `16384` blocks, ~262K tokens) in `gpu-prod` to match an NVIDIA L4's ~14–14.5 GB KV-cache pool.
   - **Idempotent dynamic-capacity pressure clamping:** When the `500ms` metrics scraper observes `vllm:kv_cache_usage_perc` (primary vLLM V1 v0.8+ metric, falling back to V0 alias `vllm:gpu_cache_usage_perc`) utilization $u \ge 0.85$ (`EvictionPressureThreshold`), invoke `ApplyKVPressure(replicaID, u)`, which clamps the replica's shadow LRU target size idempotently to $\text{target} = \lfloor (1.0 - (u - 0.80)) \cdot \text{MaxBlocksPerReplica} \rfloor$ and evicts oldest entries **only while** $\text{len}(\text{lru}) > \text{target}$, pruning dead trie leaves upward immediately. Clamping to an absolute target prevents repeated 500 ms scrapes at steady pressure from geometrically draining the entire shadow cache.
   - Immediately purge all entries for a replica via `RemoveReplica(replicaID)` whenever Kubernetes `EndpointSlice` discovery removes the pod.
3. **Composite KV-Aware Scoring (`scheduler/scheduler.go`):**
   - Compute per healthy, non-circuit-broken replica $r$, where $\text{Running}(r)$ maps to `vllm:num_requests_running`, $\text{Waiting}(r)$ maps to `vllm:num_requests_waiting`, and $\text{KVCacheUtil}(r)$ maps to `vllm:kv_cache_usage_perc` (primary vLLM V1 metric, falling back to V0 alias `vllm:gpu_cache_usage_perc`):

$$\text{EffectiveQueue}(r) = \text{Running}(r) + \text{Waiting}(r) + \text{LocalInFlightDelta}(r)$$

$$\text{Score}(r) = w_p \cdot \text{PrefixMatchRatio}(r) - w_k \cdot \text{KVCacheUtil}(r) - w_q \cdot \min\!\left(1.0,\; \frac{\text{EffectiveQueue}(r)}{Q_{\text{norm}}}\right) - \text{Penalty}(r)$$

   - Default weights: $w_p = 1.0$, $w_k = 0.65$, $w_q = 0.50$, $Q_{\text{norm}} = 16.0$.
   - **Quadratic saturation penalty:** For $\text{KVCacheUtil}(r) > 0.90$, add $2.0 \cdot \left(\frac{\text{KVCacheUtil}(r) - 0.90}{0.10}\right)^2$, which exceeds $w_p = 1.0$ past `~0.971` utilization so memory safety cleanly overrides even a 100% prefix hit.
   - **Staleness penalty:** Add `0.75` if a replica misses `StaleThreshold = 3` consecutive scrapes.
   - **Anti-herding local accounting:** Increment an atomic `InFlight(r)` counter immediately on selection (released idempotently via `sync.Once` on stream completion) to prevent burst stampedes within a single 500 ms scrape interval.
   - Expose `round-robin`, `least-queue`, and `prefix-kv-aware` selectable per request via `X-InferGrid-Policy` for controlled A/B/C evaluation on the same live cluster.

### Why Each Mechanism Is Essential

- **Chained hashes over independent block hashes:** Causal self-attention makes block $i$'s KV tensors depend on every preceding block $0 \dots i-1$. Chaining guarantees identical hash keys only when the full leading prefix matches.
- **Prefix trie over full-prompt hashing:** Multi-turn conversations append new user messages to growing histories. Hashing only the complete prompt misses every follow-up turn; walking the trie computes exact partial longest-prefix ratios for all candidate replicas in a single $O(\text{len}(\text{blocks}))$ pass.
- **Idempotent dynamic-capacity clamping over fixed-size LRU:** Without feedback from live `vllm:kv_cache_usage_perc` (or V0 fallback `vllm:gpu_cache_usage_perc`), the router's shadow trie drifts from GPU reality when long decode batches squeeze vLLM's idle prefix cache, causing "phantom prefix hits" that send traffic to replicas that already evicted the prefix. Conversely, evicting a relative fraction on every 500 ms scrape would geometrically wipe the cache during sustained pressure; clamping to $\lfloor (1.0 - (u - 0.80)) \cdot \text{MaxBlocksPerReplica} \rfloor$ keeps eviction strictly idempotent.
- **Quadratic saturation barrier over hard cutoffs or linear weights:** Keeps moderate utilization (`< 0.90`) strictly locality-driven, smoothly ramps backpressure between `0.90` and `0.97`, and decisively sheds hotspots before vLLM hits 100% block exhaustion and triggers costly sequence preemptions.

## Alternatives Considered

### Alternative 1: Round-Robin / Random Load Balancing (Default Kubernetes Service)
- **Pros:**
  - Stateless, $O(1)$ per request, trivially balances request counts.
- **Cons:**
  - **Destroys prefix cache locality ($1/N$ fragmentation):** Across $N$ replicas, consecutive turns of the same conversation or shared RAG system prompt hit a different GPU $(N-1)/N$ of the time. Even worse, popular prompts get duplicated across all $N$ GPUs, shrinking aggregate cluster KV-cache capacity by $N\times$ and forcing redundant prefill FLOPs on every replica.

### Alternative 2: Pure Consistent Hashing (Rendezvous / Ring Hash on System Prompt or Tenant ID)
- **Pros:**
  - Achieves high prefix cache hit rates under uniform, evenly distributed tenant traffic with minimal memory state.
- **Cons:**
  - **Catastrophic hotspot OOMs and preemptions:** Real LLM traffic is heavily Zipfian (a single popular agent workflow or viral tenant can generate 40–60% of RPS). Pure consistent hashing pins all of that tenant's concurrent requests onto a single GPU until its KV cache saturates, triggering queueing spikes, KV preemptions, and OOMs while sibling GPUs sit largely idle.
  - **Poor partial-prefix handling:** Hashing a single key (e.g., first message or tenant ID) cannot track multi-turn growing prefixes or overlapping RAG document prefixes across distinct users.

### Alternative 3: Pure Least-Queue (or Power-of-Two-Choices on Running + Waiting)
- **Pros:**
  - Strong queue balance and protection against single-replica request pile-ups; requires no prefix state.
- **Cons:**
  - **Wastes prefill compute:** Routes every shared-prefix prompt to whichever replica happens to have one fewer active sequence, throwing away warm KV blocks and burning Tensor Core cycles to recompute 1,500–3,000 prompt tokens repeatedly — directly inflating p50/p95/p99 TTFT and reducing cluster throughput.

### Alternative 4: Direct vLLM Block-Table RPC / External Shared Redis Prefix Index
- **Pros:**
  - Exact ground-truth KV block residency (if vLLM exposes block-table queries) and shared state across horizontally scaled router replicas.
- **Cons:**
  - Requires non-standard vLLM patches or per-request network RPC round-trips (adding latency and availability dependencies on the routing hot path). Rejected for InferGrid's primary design to remain 100% compatible with stock `vllm/vllm-openai` and keep routing latency in the microsecond range.

## Consequences & Trade-offs

- **Positive:** Combines high prefix cache hit rates during steady state with automatic hotspot shedding above 90% KV utilization; requires zero modifications to vLLM; strictly bounds router memory at $O(\text{replicas} \times \text{MaxBlocksPerReplica})$ via upward trie pruning; enables controlled single-cluster policy benchmarking via `X-InferGrid-Policy`.
- **Trade-off (Byte vs. Token Chunking):** Fixed 64-byte chunking approximates vLLM's 16-token blocks without importing a model-specific tokenizer. Rare byte-offset shifts near multi-byte Unicode characters or BPE boundary splits can slightly misalign the final matched block, though long shared prefixes remain well aligned across leading blocks.
- **Trade-off (Single-Process In-Memory State):** The trie, dynamic LRU, and `InFlight` counters live in router memory. A single Go router easily handles thousands of concurrent LLM streams (far exceeding typical small-to-medium GPU clusters); scaling to multiple active router replicas in massive deployments would require either tenant-sticky L7 ingress or periodic prefix-summary gossiping.

## Verification Criteria

1. `router/internal/prefix` unit tests (`go test -race -v ./internal/prefix/...`) prove:
   - Identical chained block hashes for shared prefixes with differing user suffixes.
   - Exact longest contiguous `MatchRatios` across multiple replicas.
   - Bounded LRU eviction and dead-branch trie pruning at `MaxBlocksPerReplica`.
   - Proactive eviction under `ApplyKVPressure(replica, 0.95)` when `EvictionPressureThreshold = 0.85`.
   - Complete purge on `RemoveReplica` and race-free concurrent access.
2. `router/internal/scheduler` unit tests (`go test -race -v ./internal/scheduler/...`) prove:
   - Preference for warm prefix replicas at normal load.
   - Quadratic saturation shedding when a warm replica (`PrefixMatchRatio = 1.0`) hits `KVCacheUtil = 0.98`.
   - Staleness penalty (`0.75`) preference for fresh replicas.
   - Immediate local `InFlight` anti-herding on consecutive selections.
3. End-to-end benchmarks (`infergrid-bench compare`) demonstrate measurable p99 TTFT reduction and SLO goodput gain for `prefix-kv-aware` over both `round-robin` and `least-queue`.
