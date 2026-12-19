"""Isolated vLLM V1 + V0 Prometheus metrics registry for the simulator.

Exposes exact vLLM metric names (``vllm:*``) on an isolated
:class:`prometheus_client.CollectorRegistry` so multiple simulator instances
can run side-by-side inside unit tests without global registry collisions.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Histogram buckets tuned to span both fast local simulator timings and real GPU runs.
TTFT_BUCKETS = (
    0.001,
    0.005,
    0.01,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    2.5,
    5.0,
    7.5,
    10.0,
    20.0,
    40.0,
    80.0,
)

TPOT_BUCKETS = (
    0.005,
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.3,
    0.5,
    1.0,
    2.5,
    5.0,
)

E2E_BUCKETS = (
    0.05,
    0.1,
    0.2,
    0.3,
    0.5,
    0.75,
    1.0,
    1.5,
    2.5,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    60.0,
)

PROMETHEUS_CONTENT_TYPE = CONTENT_TYPE_LATEST


class SimMetrics:
    """Container for vLLM-compatible Prometheus metrics bound to one replica."""

    def __init__(self, model_name: str, engine: str = "0") -> None:
        self.registry = CollectorRegistry()
        self._model_name = model_name
        self._engine = engine
        label_names = ("model_name", "engine")
        label_values = {"model_name": model_name, "engine": engine}

        self._kv_cache_usage_family = Gauge(
            "vllm:kv_cache_usage_perc",
            "KV-cache usage. 1 means 100 percent usage.",
            label_names,
            registry=self.registry,
        )
        self._gpu_cache_usage_family = Gauge(
            "vllm:gpu_cache_usage_perc",
            "vLLM V0 compatibility alias for KV-cache usage. 1 means 100 percent usage.",
            label_names,
            registry=self.registry,
        )
        self._num_requests_running_family = Gauge(
            "vllm:num_requests_running",
            "Number of requests currently running in execution batches.",
            label_names,
            registry=self.registry,
        )
        self._num_requests_waiting_family = Gauge(
            "vllm:num_requests_waiting",
            "Number of requests waiting to be admitted for execution.",
            label_names,
            registry=self.registry,
        )
        self._num_preemptions_family = Counter(
            "vllm:num_preemptions_total",
            "Cumulative number of KV-cache preemptions/requeues triggered under memory pressure.",
            label_names,
            registry=self.registry,
        )
        self._prefix_cache_queries_family = Counter(
            "vllm:prefix_cache_queries_total",
            "Total number of prefix cache blocks queried.",
            label_names,
            registry=self.registry,
        )
        self._prefix_cache_hits_family = Counter(
            "vllm:prefix_cache_hits_total",
            "Total number of prefix cache blocks matched from KV cache.",
            label_names,
            registry=self.registry,
        )
        self._ttft_family = Histogram(
            "vllm:time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            label_names,
            buckets=TTFT_BUCKETS,
            registry=self.registry,
        )
        self._tpot_family = Histogram(
            "vllm:time_per_output_token_seconds",
            "Histogram of time per output token (inter-token latency) in seconds.",
            label_names,
            buckets=TPOT_BUCKETS,
            registry=self.registry,
        )
        self._e2e_family = Histogram(
            "vllm:e2e_request_latency_seconds",
            "Histogram of end-to-end request latency in seconds.",
            label_names,
            buckets=E2E_BUCKETS,
            registry=self.registry,
        )

        # Pre-bind label series so /metrics immediately emits 0-valued series at startup.
        self._kv_cache_usage = self._kv_cache_usage_family.labels(**label_values)
        self._gpu_cache_usage = self._gpu_cache_usage_family.labels(**label_values)
        self._num_requests_running = self._num_requests_running_family.labels(**label_values)
        self._num_requests_waiting = self._num_requests_waiting_family.labels(**label_values)
        self._num_preemptions = self._num_preemptions_family.labels(**label_values)
        self._prefix_cache_queries = self._prefix_cache_queries_family.labels(**label_values)
        self._prefix_cache_hits = self._prefix_cache_hits_family.labels(**label_values)
        self._ttft = self._ttft_family.labels(**label_values)
        self._tpot = self._tpot_family.labels(**label_values)
        self._e2e = self._e2e_family.labels(**label_values)

    @property
    def labels(self) -> dict[str, str]:
        return {"model_name": self._model_name, "engine": self._engine}

    def set_kv_cache_usage(self, ratio: float) -> None:
        """Update both V1 ``vllm:kv_cache_usage_perc`` and V0 ``vllm:gpu_cache_usage_perc``."""
        clamped = min(1.0, max(0.0, float(ratio)))
        self._kv_cache_usage.set(clamped)
        self._gpu_cache_usage.set(clamped)

    def set_requests_running(self, count: int) -> None:
        self._num_requests_running.set(max(0, count))

    def set_requests_waiting(self, count: int) -> None:
        self._num_requests_waiting.set(max(0, count))

    def inc_preemptions(self, amount: int = 1) -> None:
        if amount > 0:
            self._num_preemptions.inc(amount)

    def record_prefix_cache_query(self, total_blocks: int, matched_blocks: int) -> None:
        """Record queried and matched prefix block counts so hits/queries equals hit rate."""
        if total_blocks > 0:
            self._prefix_cache_queries.inc(total_blocks)
        if matched_blocks > 0:
            self._prefix_cache_hits.inc(min(matched_blocks, total_blocks))

    def observe_ttft(self, seconds: float) -> None:
        if seconds >= 0.0:
            self._ttft.observe(seconds)

    def observe_tpot(self, seconds: float) -> None:
        if seconds >= 0.0:
            self._tpot.observe(seconds)

    def observe_e2e(self, seconds: float) -> None:
        if seconds >= 0.0:
            self._e2e.observe(seconds)

    def render_latest(self) -> bytes:
        """Serialize all registered metrics in Prometheus text exposition format."""
        return generate_latest(self.registry)
