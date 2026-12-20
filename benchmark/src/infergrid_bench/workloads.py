"""Deterministic multi-tenant shared-prefix, Poisson, and KEDA burst workload generators."""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Sequence

from pydantic import BaseModel, Field

DEFAULT_USER_PROMPT_TOKENS = 32

_DOMAINS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "distributed-consensus",
        "Raft and Byzantine state-machine replication engineering runbook",
        (
            "leader election timeout jitter",
            "log compaction snapshot chunking",
            "quorum intersection verification",
            "linearizable read-index lease tracking",
            "pre-vote network partition guard",
            "WAL fsync group-commit batching",
        ),
    ),
    (
        "gpu-inference-serving",
        "PagedAttention KV-cache memory allocator and continuous batching specification",
        (
            "block-table copy-on-write refcounting",
            "automatic prefix caching hash chain",
            "chunked prefill token budget scheduling",
            "VRAM headroom preemption watermark",
            "FP8/AWQ dequantization tensor-core throughput",
            "CUDA graph decode capture batch buckets",
        ),
    ),
    (
        "kubernetes-networking",
        "EndpointSlice headless service discovery and L7 streaming proxy handbook",
        (
            "unbuffered SSE chunk flushing",
            "pre-first-byte retry idempotency boundary",
            "per-replica circuit breaker half-open probing",
            "conntrack table sizing under keep-alive pools",
            "kube-proxy bypass via direct pod IP routing",
            "graceful SIGTERM readiness probe draining",
        ),
    ),
    (
        "storage-engine-internals",
        "LSM-tree write amplification, compaction tiering, and NVMe I/O scheduling guide",
        (
            "leveled compaction overlap scoring",
            "Bloom filter bits-per-key false-positive budget",
            "io_uring submission queue polling depth",
            "direct-IO page-cache bypass alignment",
            "tombstone range-deletion garbage collection",
            "write-stall backpressure pacing windows",
        ),
    ),
    (
        "observability-sre",
        "Prometheus histogram quantile telemetry, OpenTelemetry tracing, and SLO alerting",
        (
            "promql histogram_quantile bucket alignment",
            "KEDA metricType Value tolerance calibration",
            "exemplar trace-ID linkage on TTFT breaches",
            "DCGM NVLink thermal throttling diagnostics",
            "burn-rate multi-window error budget alerts",
            "high-cardinality label lifecycle pruning",
        ),
    ),
    (
        "security-isolation",
        "Multi-tenant sandbox isolation, zero-trust RBAC, and supply-chain verification",
        (
            "namespace-scoped EndpointSlice least privilege",
            "distroless non-root read-only container rootfs",
            "seccomp syscall profile enforcement",
            "mutual TLS workload identity rotation",
            "bounded request-body memory exhaustion limits",
            "deterministic lockfile digest pinning",
        ),
    ),
    (
        "compiler-kernels",
        "GPU warp-level tiling, shared-memory bank conflict elimination, and kernel fusion",
        (
            "FlashAttention online softmax tile accumulation",
            "coalesced HBM global memory burst reads",
            "shared-memory swizzled layout padding",
            "register pressure occupancy trade-offs",
            "asynchronous cp.async double buffering",
            "persistent kernel stream-K load balancing",
        ),
    ),
    (
        "cloud-infrastructure",
        "Ephemeral Terraform GPU cluster provisioning and idempotent Ansible node configuration",
        (
            "spot instance preemption grace-period draining",
            "NVIDIA persistence daemon cold-start mitigation",
            "hostPath model weight cache warm sharing",
            "containerd NVIDIA runtime default registration",
            "kernel sysctl somaxconn backlog tuning",
            "GitOps sync-wave dependency ordering",
        ),
    ),
)

_QUESTION_TEMPLATES: tuple[str, ...] = (
    "Explain the primary bottleneck when {topic} interacts with {metric} above {threshold}%.",
    "Draft a concise triage checklist for degraded {metric} caused by {topic} at p99.",
    "Compare two mitigation strategies for {topic} without regressing {metric} under burst load.",
    "What invariant must hold during {topic} to prevent cascading retries on {metric}?",
    "Summarize the root-cause signal that distinguishes {topic} from upstream {metric} saturation.",
    "Recommend safe threshold bounds for {topic} when maintaining {metric} below {threshold}ms.",
)

_METRICS_POOL: tuple[str, ...] = (
    "time-to-first-token",
    "inter-token latency",
    "KV-cache utilization",
    "waiting queue depth",
    "SLO goodput",
    "prefix-cache hit ratio",
)


class PromptSample(BaseModel):
    """Single OpenAI chat-completion benchmark prompt bound to a specific tenant prefix."""

    request_id: str
    tenant_id: str
    messages: list[dict[str, str]]
    max_tokens: int = Field(ge=1)
    model: str = Field(min_length=1)


class WorkloadSpec(BaseModel):
    """Declarative specification for a deterministic shared-prefix benchmark workload."""

    name: str = "shared-prefix"
    num_requests: int = Field(ge=1)
    num_tenants: int = Field(ge=1)
    system_prompt_tokens: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    model: str = Field(min_length=1)
    seed: int = 42
    zipf_skew: float = Field(default=0.0, ge=0.0)
    prefix_namespace: str = ""

    def expected_prefix_sharing_ratio(
        self, *, user_prompt_tokens: int = DEFAULT_USER_PROMPT_TOKENS
    ) -> float:
        """Compute theoretical prompt-token prefix-reuse ratio for this workload spec."""
        return expected_prefix_sharing_ratio(
            num_requests=self.num_requests,
            num_tenants=self.num_tenants,
            system_prompt_tokens=self.system_prompt_tokens,
            user_prompt_tokens=user_prompt_tokens,
            zipf_skew=self.zipf_skew,
        )

    def generate(self) -> list[PromptSample]:
        """Materialize deterministic :class:`PromptSample` records matching this spec."""
        return generate_shared_prefix_workload(
            num_requests=self.num_requests,
            num_tenants=self.num_tenants,
            system_prompt_tokens=self.system_prompt_tokens,
            max_tokens=self.max_tokens,
            model=self.model,
            seed=self.seed,
            zipf_skew=self.zipf_skew,
            prefix_namespace=self.prefix_namespace,
        )


def _zipf_probabilities(num_tenants: int, zipf_skew: float) -> list[float]:
    if num_tenants < 1:
        raise ValueError(f"num_tenants must be >= 1, got {num_tenants}")
    if not math.isfinite(zipf_skew) or zipf_skew < 0.0:
        raise ValueError(f"zipf_skew must be finite and >= 0.0, got {zipf_skew}")
    if zipf_skew == 0.0:
        p = 1.0 / num_tenants
        return [p] * num_tenants
    raw = [1.0 / ((rank + 1) ** zipf_skew) for rank in range(num_tenants)]
    total = sum(raw)
    return [w / total for w in raw]


def _build_tenant_system_prompt(
    tenant_idx: int,
    target_bytes: int,
    seed: int,
    prefix_namespace: str = "",
) -> str:
    """Build a deterministic, pure-ASCII multi-paragraph RAG context of exact ``target_bytes``.

    The optional ``prefix_namespace`` and tenant discriminator are placed at byte offset 0 so
    neither distinct tenants nor isolated benchmark cells ever collide on the router or
    simulator's first 64-byte chained FNV-1a prefix block.
    """
    if target_bytes < 8:
        # Preserve strict per-tenant uniqueness even for tiny synthetic byte budgets.
        tag = f"{tenant_idx:0{target_bytes}x}"
        return tag[-target_bytes:]

    tenant_id = f"tenant-{tenant_idx:02d}"
    domain_name, domain_desc, topics = _DOMAINS[tenant_idx % len(_DOMAINS)]
    rng = random.Random(seed * 1_000_003 + tenant_idx * 9_973 + 17)

    ns_tag = f"ns={prefix_namespace}|" if prefix_namespace else ""
    header = (
        f"[{ns_tag}T{tenant_idx:04d}|{tenant_id}|seed={seed}|domain={domain_name}]\n"
        f"You are the dedicated technical assistant for {tenant_id}. "
        f"Ground every answer strictly in this organization's {domain_desc}.\n\n"
    )
    parts: list[str] = [header]
    current_len = len(header)
    section = 1

    while current_len < target_bytes:
        topic_a = topics[(section + tenant_idx) % len(topics)]
        topic_b = topics[(section * 3 + tenant_idx + 1) % len(topics)]
        slo_ms = rng.randint(120, 650)
        budget_pct = rng.randint(72, 94)
        node_count = rng.randint(2, 16)
        shard_id = rng.randint(1000, 9999)
        paragraph = (
            f"Section {section} ({tenant_id}::ref-{shard_id}): "
            f"In production clusters with {node_count} replicas, operators enforce {topic_a} "
            f"alongside {topic_b}. Empirical traces show that keeping saturation below "
            f"{budget_pct}% preserves p99 latency under {slo_ms}ms while preventing cache "
            f"thrashing, request preemption cascades, and head-of-line queue stalls across "
            f"concurrent multi-tenant sessions.\n\n"
        )
        parts.append(paragraph)
        current_len += len(paragraph)
        section += 1

    full_text = "".join(parts)
    return full_text[:target_bytes]


def expected_prefix_sharing_ratio(
    num_requests: int,
    num_tenants: int,
    system_prompt_tokens: int,
    *,
    user_prompt_tokens: int = DEFAULT_USER_PROMPT_TOKENS,
    zipf_skew: float = 0.0,
) -> float:
    """Compute theoretical prompt-token prefix-reuse potential in ``[0.0, 1.0]``.

    Under ideal prefix-aware routing with sufficient KV capacity, each distinct tenant suffers
    one cold miss on its first arrival, and all subsequent requests for that tenant reuse the
    entire shared system prefix:

    ``E[distinct tenants] = sum_k (1 - (1 - p_k)^N)``
    ``reuse_ratio = ((N - E[distinct]) / N) * (S / (S + U))``
    """
    if num_requests < 1:
        raise ValueError(f"num_requests must be >= 1, got {num_requests}")
    if num_tenants < 1:
        raise ValueError(f"num_tenants must be >= 1, got {num_tenants}")
    if system_prompt_tokens < 1:
        raise ValueError(f"system_prompt_tokens must be >= 1, got {system_prompt_tokens}")
    if user_prompt_tokens < 0:
        raise ValueError(f"user_prompt_tokens must be >= 0, got {user_prompt_tokens}")

    probs = _zipf_probabilities(num_tenants, zipf_skew)
    expected_distinct = sum(1.0 - ((1.0 - p) ** num_requests) for p in probs)
    repeat_request_ratio = max(0.0, (num_requests - expected_distinct) / num_requests)
    system_token_share = system_prompt_tokens / (system_prompt_tokens + user_prompt_tokens)
    return repeat_request_ratio * system_token_share


def generate_shared_prefix_workload(
    num_requests: int,
    num_tenants: int,
    system_prompt_tokens: int,
    max_tokens: int,
    model: str,
    seed: int = 42,
    zipf_skew: float = 0.0,
    prefix_namespace: str = "",
) -> list[PromptSample]:
    """Deterministically generate multi-tenant shared-prefix OpenAI chat prompts.

    Creates ``num_tenants`` distinct rich technical system prompts sized to
    ``system_prompt_tokens * 4`` ASCII bytes (never colliding on their leading prefix block),
    paired with unique per-request user questions. Setting ``zipf_skew > 0`` concentrates
    traffic onto hot tenants following a discrete Zipf distribution.
    """
    if num_requests < 1:
        raise ValueError(f"num_requests must be >= 1, got {num_requests}")
    if num_tenants < 1:
        raise ValueError(f"num_tenants must be >= 1, got {num_tenants}")
    if system_prompt_tokens < 1:
        raise ValueError(f"system_prompt_tokens must be >= 1, got {system_prompt_tokens}")
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if not model or not model.strip():
        raise ValueError("model must be a non-empty string")

    probs = _zipf_probabilities(num_tenants, zipf_skew)
    cdf: list[float] = []
    running = 0.0
    for p in probs:
        running += p
        cdf.append(running)
    cdf[-1] = 1.0  # Guard against floating-point rounding drift at upper bound.

    target_bytes = system_prompt_tokens * 4
    tenant_prompts = [
        _build_tenant_system_prompt(idx, target_bytes, seed, prefix_namespace=prefix_namespace)
        for idx in range(num_tenants)
    ]

    rng = random.Random(seed)
    samples: list[PromptSample] = []
    for req_idx in range(num_requests):
        tenant_idx = bisect.bisect_left(cdf, rng.random())
        if tenant_idx >= num_tenants:
            tenant_idx = num_tenants - 1
        tenant_id = f"tenant-{tenant_idx:02d}"

        _, _, topics = _DOMAINS[tenant_idx % len(_DOMAINS)]
        template = _QUESTION_TEMPLATES[rng.randrange(len(_QUESTION_TEMPLATES))]
        topic = topics[rng.randrange(len(topics))]
        metric = _METRICS_POOL[rng.randrange(len(_METRICS_POOL))]
        threshold = rng.randint(50, 500)
        query_nonce = rng.randint(100000, 999999)
        user_question = (
            f"[req-{req_idx:05d}|case-{query_nonce}] "
            + template.format(topic=topic, metric=metric, threshold=threshold)
        )

        samples.append(
            PromptSample(
                request_id=f"req-{req_idx:05d}",
                tenant_id=tenant_id,
                messages=[
                    {"role": "system", "content": tenant_prompts[tenant_idx]},
                    {"role": "user", "content": user_question},
                ],
                max_tokens=max_tokens,
                model=model,
            )
        )
    return samples


def generate_poisson_delays(num_requests: int, rps: float, seed: int = 42) -> list[float]:
    """Generate seeded exponential inter-arrival intervals (``0.0`` for request 0)."""
    if num_requests < 0:
        raise ValueError(f"num_requests must be >= 0, got {num_requests}")
    if not math.isfinite(rps) or rps <= 0.0:
        raise ValueError(f"rps must be finite and > 0, got {rps}")
    if num_requests == 0:
        return []
    rng = random.Random(seed)
    delays = [0.0]
    for _ in range(num_requests - 1):
        delays.append(rng.expovariate(rps))
    return delays


def delays_to_arrival_times(delays: Sequence[float]) -> list[float]:
    """Convert inter-arrival delays into cumulative arrival timestamps starting at ``0.0``."""
    arrivals: list[float] = []
    elapsed = 0.0
    for d in delays:
        if not math.isfinite(d) or d < 0.0:
            raise ValueError(f"delay must be finite and >= 0, got {d}")
        elapsed += d
        arrivals.append(elapsed)
    return arrivals


def generate_burst_schedule(
    baseline_rps: float,
    burst_rps: float,
    baseline_s: float,
    burst_s: float,
    cooldown_s: float,
    seed: int = 42,
) -> list[float]:
    """Generate step-function Poisson arrival timestamps for KEDA scale-out & recovery testing.

    Emits strictly increasing arrival timestamps (seconds from ``t = 0.0``) across three
    consecutive phases:
    1. Baseline ``[0, baseline_s)`` at ``baseline_rps``
    2. Burst ``[baseline_s, baseline_s + burst_s)`` at ``burst_rps``
    3. Cooldown ``[baseline_s + burst_s, baseline_s + burst_s + cooldown_s)`` at ``baseline_rps``
    """
    for name, val in (("baseline_rps", baseline_rps), ("burst_rps", burst_rps)):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {val}")
    for name, val in (("baseline_s", baseline_s), ("cooldown_s", cooldown_s)):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {val}")
    if not math.isfinite(burst_s) or burst_s <= 0.0:
        raise ValueError(f"burst_s must be finite and > 0, got {burst_s}")

    rng = random.Random(seed)
    phases = (
        (0.0, baseline_s, baseline_rps),
        (baseline_s, baseline_s + burst_s, burst_rps),
        (baseline_s + burst_s, baseline_s + burst_s + cooldown_s, baseline_rps),
    )

    timestamps: list[float] = []
    for start_s, end_s, rate in phases:
        if end_s <= start_s:
            continue
        t = start_s
        while True:
            t += rng.expovariate(rate)
            if t >= end_s:
                break
            timestamps.append(t)
    return timestamps
