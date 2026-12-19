"""Asynchronous mechanistic vLLM inference engine for InferGrid simulator."""

from __future__ import annotations

import asyncio
import math
import random
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

from infergrid_sim.config import SimConfig
from infergrid_sim.kv_cache import (
    AllocationHandle,
    KVCachePool,
    PreemptionRequired,
    canonicalize_prompt,
    extract_and_chunk,
)
from infergrid_sim.metrics import SimMetrics

_VOCAB: tuple[str, ...] = (
    " The",
    " cached",
    " prefix",
    " KV",
    " block",
    " stream",
    " delivers",
    " low",
    " latency",
    " token",
    " generation",
    " across",
    " balanced",
    " GPU",
    " replicas",
    ".",
)


class InjectedFaultError(Exception):
    """Raised when ``SIM_INJECT_ERROR_RATE`` triggers a deterministic HTTP 500 fault."""


class EngineOverloadedError(Exception):
    """Raised when KV-cache preemption retries exceed ``preemption_max_wait_ms``."""


class ContextLengthExceededError(Exception):
    """Raised when a request's required prefix + decode blocks exceed ``total_kv_blocks``."""


@dataclass(slots=True)
class CompletionResult:
    """Aggregated result of a completed non-streaming inference request."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    matched_prefix_blocks: int
    total_prefix_blocks: int


class AdmittedRequest:
    """Represents a request admitted into an execution slot with allocated KV blocks.

    Callers must guarantee :meth:`release` is invoked (typically via
    :meth:`InferenceEngine.stream_tokens` or :meth:`InferenceEngine.complete`),
    even on client disconnect or cancellation. :meth:`release` is idempotent.
    """

    def __init__(
        self,
        *,
        engine: InferenceEngine,
        handle: AllocationHandle,
        prompt_tokens: int,
        output_tokens: int,
        matched_blocks: int,
        total_prefix_blocks: int,
        uncached_tokens: int,
        request_start: float,
    ) -> None:
        self._engine = engine
        self._handle = handle
        self._released = False
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.matched_blocks = matched_blocks
        self.total_prefix_blocks = total_prefix_blocks
        self.uncached_tokens = uncached_tokens
        self.request_start = request_start

    def release(self) -> None:
        """Idempotently release KV-cache blocks, running count, and concurrency slot."""
        if self._released:
            return
        self._released = True
        self._engine._release_admitted(self._handle)


class InferenceEngine:
    """Faithful async vLLM inference simulator backed by :class:`KVCachePool`.

    Models:
    - Bounded continuous-batching concurrency via ``asyncio.Semaphore(max_num_seqs)``
      with live ``vllm:num_requests_waiting`` and ``vllm:num_requests_running`` gauges.
    - Exact 64-byte chained FNV-1a prefix matching and refcounted PagedAttention
      block allocation with LRU idle eviction and bounded preemption requeuing.
    - Prefill TTFT scaling linearly with *uncached* prompt tokens so prefix cache
      hits yield realistic prefill speedups.
    - Inter-token decode latency (TPOT/ITL) scaling with concurrent batch size.
    """

    def __init__(
        self,
        config: SimConfig,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self._rng = rng if rng is not None else random.Random()
        self.kv_pool = KVCachePool(
            total_blocks=config.total_kv_blocks,
            pinned_blocks=config.inject_kv_pressure_blocks,
        )
        self.metrics = SimMetrics(model_name=config.model_name)
        self._semaphore = asyncio.Semaphore(config.max_num_seqs)
        self._waiting = 0
        self._running = 0

        # Initialize Prometheus gauges immediately so pinned KV pressure is visible on startup.
        self._sync_metrics()

    @property
    def waiting_requests(self) -> int:
        return self._waiting

    @property
    def running_requests(self) -> int:
        return self._running

    def _sync_metrics(self) -> None:
        self.metrics.set_kv_cache_usage(self.kv_pool.usage_ratio())
        self.metrics.set_requests_running(self._running)
        self.metrics.set_requests_waiting(self._waiting)

    def _sync_kv_usage(self) -> None:
        self.metrics.set_kv_cache_usage(self.kv_pool.usage_ratio())

    def _inc_waiting(self) -> None:
        self._waiting += 1
        self.metrics.set_requests_waiting(self._waiting)

    def _dec_waiting(self) -> None:
        self._waiting = max(0, self._waiting - 1)
        self.metrics.set_requests_waiting(self._waiting)

    def _inc_running(self) -> None:
        self._running += 1
        self.metrics.set_requests_running(self._running)

    def _dec_running(self) -> None:
        self._running = max(0, self._running - 1)
        self.metrics.set_requests_running(self._running)

    def _release_admitted(self, handle: AllocationHandle) -> None:
        self.kv_pool.release(handle)
        self._sync_kv_usage()
        self._dec_running()
        self._semaphore.release()

    def clamp_max_tokens(self, requested: int | None) -> int:
        """Clamp caller-supplied ``max_tokens`` into ``[1, max_output_tokens]``."""
        if requested is None:
            return self.config.default_max_tokens
        return max(1, min(int(requested), self.config.max_output_tokens))

    async def admit(
        self,
        payload: Mapping[str, Any],
        max_tokens: int | None = None,
    ) -> AdmittedRequest:
        """Admit a request into the engine, allocating KV blocks with preemption retries.

        Runs before streaming response headers are committed so chaos 500 faults
        and KV exhaustion 503 errors return proper HTTP status codes to the router.
        """
        if self.config.inject_error_rate > 0.0 and (
            self.config.inject_error_rate >= 1.0
            or self._rng.random() < self.config.inject_error_rate
        ):
            raise InjectedFaultError("simulated upstream inference error")

        request_start = time.monotonic()
        output_tokens = self.clamp_max_tokens(max_tokens)
        canonical = canonicalize_prompt(payload, self.config.max_prefix_bytes)
        prompt_blocks = extract_and_chunk(
            payload,
            block_size_bytes=self.config.block_size_bytes,
            max_prefix_bytes=self.config.max_prefix_bytes,
        )

        bytes_per_token = self.config.block_size_bytes / self.config.tokens_per_block
        prompt_tokens = max(1, math.ceil(len(canonical) / bytes_per_token)) if canonical else 1
        decode_blocks = max(1, math.ceil(output_tokens / self.config.tokens_per_block))

        required_blocks = len(set(prompt_blocks)) + decode_blocks
        if required_blocks > self.config.total_kv_blocks:
            raise ContextLengthExceededError(
                f"Request requires {required_blocks} KV blocks, exceeding pool capacity "
                f"({self.config.total_kv_blocks} blocks)"
            )

        deadline = request_start + (self.config.preemption_max_wait_ms / 1000.0)
        handle: AllocationHandle | None = None
        matched_blocks = 0
        acquired_slot = False
        waiting_counted = False

        try:
            while True:
                if not waiting_counted:
                    self._inc_waiting()
                    waiting_counted = True

                await self._semaphore.acquire()
                acquired_slot = True

                self._dec_waiting()
                waiting_counted = False
                self._inc_running()

                matched_blocks = self.kv_pool.match_prefix(prompt_blocks)
                try:
                    handle = self.kv_pool.allocate_active(
                        prompt_blocks,
                        extra_decode_blocks=decode_blocks,
                    )
                    self._sync_kv_usage()
                    break
                except PreemptionRequired:
                    self._dec_running()
                    self._semaphore.release()
                    acquired_slot = False
                    self.metrics.inc_preemptions(1)

                    now = time.monotonic()
                    if now >= deadline:
                        raise EngineOverloadedError(
                            "KV-cache pool exhausted after preemption retries"
                        ) from None

                    self._inc_waiting()
                    waiting_counted = True
                    sleep_s = min(
                        self.config.preemption_requeue_delay_ms / 1000.0,
                        max(0.0, deadline - now),
                    )
                    await asyncio.sleep(sleep_s)
        except BaseException:
            if waiting_counted:
                self._dec_waiting()
            if handle is not None:
                self.kv_pool.release(handle)
                self._sync_kv_usage()
            if acquired_slot:
                self._dec_running()
                self._semaphore.release()
            raise

        # Record prefix cache query once upon admission so hits/queries equals exact hit ratio.
        total_prefix_blocks = len(prompt_blocks)
        if total_prefix_blocks > 0:
            self.metrics.record_prefix_cache_query(
                total_blocks=total_prefix_blocks,
                matched_blocks=matched_blocks,
            )
        elif canonical:
            self.metrics.record_prefix_cache_query(total_blocks=1, matched_blocks=0)

        cached_tokens = min(prompt_tokens, matched_blocks * self.config.tokens_per_block)
        uncached_tokens = max(0, prompt_tokens - cached_tokens)

        return AdmittedRequest(
            engine=self,
            handle=handle,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            matched_blocks=matched_blocks,
            total_prefix_blocks=total_prefix_blocks,
            uncached_tokens=uncached_tokens,
            request_start=request_start,
        )

    async def stream_tokens(self, admitted: AdmittedRequest) -> AsyncIterator[str]:
        """Simulate prefill + batched autoregressive decode and always release KV blocks."""
        try:
            prefill_ms = (
                self.config.base_prefill_overhead_ms
                + self.config.inject_extra_prefill_ms
                + (admitted.uncached_tokens * self.config.prefill_ms_per_token)
            )
            if prefill_ms > 0.0:
                await asyncio.sleep(prefill_ms / 1000.0)

            first_token_ts = time.monotonic()
            self.metrics.observe_ttft(first_token_ts - admitted.request_start)

            # First token is emitted directly at the end of prefill.
            yield _token_for_index(0)
            prev_token_ts = first_token_ts

            for idx in range(1, admitted.output_tokens):
                contention = 1.0 + (
                    self.config.batch_contention_factor * max(0, self._running - 1)
                )
                itl_ms = self.config.base_itl_ms * contention
                if itl_ms > 0.0:
                    await asyncio.sleep(itl_ms / 1000.0)
                now = time.monotonic()
                self.metrics.observe_tpot(now - prev_token_ts)
                prev_token_ts = now
                yield _token_for_index(idx)

            self.metrics.observe_e2e(time.monotonic() - admitted.request_start)
        finally:
            admitted.release()

    async def complete(self, admitted: AdmittedRequest) -> CompletionResult:
        """Execute a full non-streaming completion and return aggregated text + usage."""
        tokens: list[str] = []
        try:
            async for token in self.stream_tokens(admitted):
                tokens.append(token)
        finally:
            admitted.release()

        return CompletionResult(
            text="".join(tokens),
            prompt_tokens=admitted.prompt_tokens,
            completion_tokens=len(tokens),
            matched_prefix_blocks=admitted.matched_blocks,
            total_prefix_blocks=admitted.total_prefix_blocks,
        )


def _token_for_index(index: int) -> str:
    token = _VOCAB[index % len(_VOCAB)]
    return token.lstrip() if index == 0 else token
