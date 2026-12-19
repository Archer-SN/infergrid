"""Async OpenAI SSE load generator with monotonic TTFT/TPOT/E2E timing and warmup support."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Sequence

import httpx

from infergrid_bench.stats import RequestResult, RunSummary, summarize_results
from infergrid_bench.workloads import PromptSample

HEADER_POLICY = "X-InferGrid-Policy"
HEADER_REPLICA = "X-InferGrid-Replica"
HEADER_PREFIX_MATCH = "X-InferGrid-Prefix-Match"

DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=30.0)


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        val = float(stripped)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _extract_sse_content(chunk: object) -> str | None:
    """Extract non-empty streamed token content from an OpenAI SSE JSON chunk."""
    if not isinstance(chunk, dict):
        return None
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    delta = first.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str) and content != "":
            return content
    text = first.get("text")
    if isinstance(text, str) and text != "":
        return text
    return None


def _build_async_client(
    *,
    concurrency: int,
    transport: httpx.AsyncBaseTransport | None,
    timeout: httpx.Timeout | None,
) -> httpx.AsyncClient:
    eff_timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
    if transport is not None:
        return httpx.AsyncClient(transport=transport, timeout=eff_timeout)
    pool_size = max(concurrency * 2, 64)
    limits = httpx.Limits(
        max_connections=pool_size,
        max_keepalive_connections=pool_size,
    )
    return httpx.AsyncClient(limits=limits, timeout=eff_timeout)


async def send_streaming_request(
    client: httpx.AsyncClient,
    base_url: str,
    sample: PromptSample,
    *,
    policy: str,
    concurrency: int,
) -> RequestResult:
    """Send one streaming ``POST /v1/chat/completions`` request and measure SSE latencies."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        HEADER_POLICY: policy,
    }
    payload = {
        "model": sample.model,
        "messages": sample.messages,
        "max_tokens": sample.max_tokens,
        "stream": True,
    }

    t_start = time.perf_counter()
    status_code = 0
    replica: str | None = None
    predicted_prefix_ratio: float | None = None

    try:
        async with client.stream("POST", url, json=payload, headers=headers) as response:
            status_code = response.status_code
            raw_replica = response.headers.get(HEADER_REPLICA)
            replica = raw_replica.strip() if raw_replica and raw_replica.strip() else None
            predicted_prefix_ratio = _parse_optional_float(
                response.headers.get(HEADER_PREFIX_MATCH)
            )

            if status_code < 200 or status_code >= 300:
                body_bytes = await response.aread()
                snippet = body_bytes.decode("utf-8", errors="replace").strip()[:256]
                t_end = time.perf_counter()
                err_msg = f"HTTP {status_code}: {snippet}" if snippet else f"HTTP {status_code}"
                return RequestResult(
                    request_id=sample.request_id,
                    policy=policy,
                    concurrency=concurrency,
                    tenant_id=sample.tenant_id,
                    status_code=status_code,
                    ok=False,
                    error=err_msg,
                    e2e_ms=(t_end - t_start) * 1000.0,
                    output_tokens=0,
                    replica=replica,
                    predicted_prefix_ratio=predicted_prefix_ratio,
                    started_at_s=t_start,
                    finished_at_s=t_end,
                )

            t_first_token: float | None = None
            t_done: float | None = None
            output_tokens = 0
            seen_done = False

            async for raw_line in response.aiter_lines():
                if seen_done:
                    continue
                line = raw_line.strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    t_done = time.perf_counter()
                    seen_done = True
                    continue
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if _extract_sse_content(chunk) is not None:
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    output_tokens += 1

            t_end = t_done if t_done is not None else time.perf_counter()

            if output_tokens == 0 or t_first_token is None:
                return RequestResult(
                    request_id=sample.request_id,
                    policy=policy,
                    concurrency=concurrency,
                    tenant_id=sample.tenant_id,
                    status_code=status_code,
                    ok=False,
                    error="empty SSE stream (0 output tokens)",
                    e2e_ms=(t_end - t_start) * 1000.0,
                    output_tokens=0,
                    replica=replica,
                    predicted_prefix_ratio=predicted_prefix_ratio,
                    started_at_s=t_start,
                    finished_at_s=t_end,
                )

            ttft_ms = max((t_first_token - t_start) * 1000.0, 0.0)
            e2e_ms = max((t_end - t_start) * 1000.0, ttft_ms)
            tpot_ms = (e2e_ms - ttft_ms) / (output_tokens - 1) if output_tokens >= 2 else 0.0

            return RequestResult(
                request_id=sample.request_id,
                policy=policy,
                concurrency=concurrency,
                tenant_id=sample.tenant_id,
                status_code=status_code,
                ok=True,
                error=None,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                e2e_ms=e2e_ms,
                output_tokens=output_tokens,
                replica=replica,
                predicted_prefix_ratio=predicted_prefix_ratio,
                started_at_s=t_start,
                finished_at_s=t_end,
            )

    except (httpx.HTTPError, TimeoutError, OSError) as exc:
        t_end = time.perf_counter()
        return RequestResult(
            request_id=sample.request_id,
            policy=policy,
            concurrency=concurrency,
            tenant_id=sample.tenant_id,
            status_code=status_code,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            e2e_ms=(t_end - t_start) * 1000.0,
            output_tokens=0,
            replica=replica,
            predicted_prefix_ratio=predicted_prefix_ratio,
            started_at_s=t_start,
            finished_at_s=t_end,
        )


async def _run_warmup(
    client: httpx.AsyncClient,
    base_url: str,
    samples: Sequence[PromptSample],
    *,
    policy: str,
    concurrency: int,
    warmup_requests: int,
) -> None:
    if warmup_requests <= 0 or not samples:
        return
    sem = asyncio.Semaphore(concurrency)

    async def _one(idx: int) -> None:
        base_sample = samples[idx % len(samples)]
        warmup_sample = base_sample.model_copy(update={"request_id": f"warmup-{idx:04d}"})
        async with sem:
            await send_streaming_request(
                client,
                base_url,
                warmup_sample,
                policy=policy,
                concurrency=concurrency,
            )

    await asyncio.gather(*(_one(i) for i in range(warmup_requests)))


async def run_concurrency_benchmark(
    base_url: str,
    samples: Sequence[PromptSample],
    *,
    policy: str,
    concurrency: int,
    warmup_requests: int = 0,
    workload: str = "shared-prefix",
    slo_ttft_ms: float = 500.0,
    slo_tpot_ms: float = 50.0,
    client: httpx.AsyncClient | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: httpx.Timeout | None = None,
) -> tuple[list[RequestResult], RunSummary]:
    """Execute ``samples`` in closed-loop concurrency mode bounded by ``asyncio.Semaphore``."""
    if not base_url or not base_url.strip():
        raise ValueError("base_url must be non-empty")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if warmup_requests < 0:
        raise ValueError(f"warmup_requests must be >= 0, got {warmup_requests}")

    owns_client = client is None
    active_client = (
        client
        if client is not None
        else _build_async_client(concurrency=concurrency, transport=transport, timeout=timeout)
    )

    try:
        await _run_warmup(
            active_client,
            base_url,
            samples,
            policy=policy,
            concurrency=concurrency,
            warmup_requests=warmup_requests,
        )

        sem = asyncio.Semaphore(concurrency)

        async def _worker(sample: PromptSample) -> RequestResult:
            async with sem:
                return await send_streaming_request(
                    active_client,
                    base_url,
                    sample,
                    policy=policy,
                    concurrency=concurrency,
                )

        sweep_start = time.perf_counter()
        results = list(await asyncio.gather(*(_worker(sample) for sample in samples)))
        duration_s = max(time.perf_counter() - sweep_start, 0.0)
    finally:
        if owns_client:
            await active_client.aclose()

    summary = summarize_results(
        results,
        policy=policy,
        concurrency=concurrency,
        workload=workload,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
        duration_s=duration_s,
    )
    return results, summary


async def run_scheduled_benchmark(
    base_url: str,
    samples: Sequence[PromptSample],
    arrival_times_s: Sequence[float],
    *,
    policy: str,
    max_concurrency: int = 64,
    warmup_requests: int = 0,
    workload: str = "poisson",
    slo_ttft_ms: float = 500.0,
    slo_tpot_ms: float = 50.0,
    client: httpx.AsyncClient | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: httpx.Timeout | None = None,
) -> tuple[list[RequestResult], RunSummary]:
    """Execute ``samples`` according to open-loop scheduled arrival timestamps (seconds)."""
    if not base_url or not base_url.strip():
        raise ValueError("base_url must be non-empty")
    if len(samples) != len(arrival_times_s):
        raise ValueError(
            f"samples ({len(samples)}) and arrival_times_s ({len(arrival_times_s)}) "
            "must have the same length"
        )
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
    if warmup_requests < 0:
        raise ValueError(f"warmup_requests must be >= 0, got {warmup_requests}")
    for idx, t in enumerate(arrival_times_s):
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"arrival_times_s[{idx}] must be finite and >= 0, got {t!r}")

    owns_client = client is None
    active_client = (
        client
        if client is not None
        else _build_async_client(
            concurrency=max_concurrency,
            transport=transport,
            timeout=timeout,
        )
    )

    try:
        await _run_warmup(
            active_client,
            base_url,
            samples,
            policy=policy,
            concurrency=max_concurrency,
            warmup_requests=warmup_requests,
        )

        sem = asyncio.Semaphore(max_concurrency)
        t0 = time.perf_counter()

        async def _scheduled_worker(sample: PromptSample, target_offset_s: float) -> RequestResult:
            remaining = (t0 + target_offset_s) - time.perf_counter()
            if remaining > 0.0:
                await asyncio.sleep(remaining)
            async with sem:
                return await send_streaming_request(
                    active_client,
                    base_url,
                    sample,
                    policy=policy,
                    concurrency=max_concurrency,
                )

        results = list(
            await asyncio.gather(
                *(
                    _scheduled_worker(sample, arrival_s)
                    for sample, arrival_s in zip(samples, arrival_times_s, strict=True)
                )
            )
        )
        duration_s = max(time.perf_counter() - t0, 0.0)
    finally:
        if owns_client:
            await active_client.aclose()

    summary = summarize_results(
        results,
        policy=policy,
        concurrency=max_concurrency,
        workload=workload,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
        duration_s=duration_s,
    )
    return results, summary
