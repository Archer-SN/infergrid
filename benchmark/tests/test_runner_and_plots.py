"""Unit & integration tests for runner.py, plots.py, and cli.py using httpx.MockTransport."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from infergrid_bench.cli import main as cli_main
from infergrid_bench.plots import (
    generate_all_plots,
    plot_goodput_comparison,
    plot_pareto_throughput_vs_p99_ttft,
    plot_ttft_cdf,
)
from infergrid_bench.runner import (
    HEADER_POLICY,
    HEADER_PREFIX_MATCH,
    HEADER_REPLICA,
    run_concurrency_benchmark,
    run_scheduled_benchmark,
)
from infergrid_bench.stats import RequestResult, RunSummary
from infergrid_bench.workloads import generate_shared_prefix_workload

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class _AsyncSSEStream(httpx.AsyncByteStream):
    """Deterministic async SSE byte stream with configurable prefill and inter-token delays."""

    def __init__(
        self,
        tokens: list[str],
        *,
        prefill_s: float = 0.01,
        itl_s: float = 0.005,
        emit_empty_role_chunk: bool = True,
    ) -> None:
        self._tokens = tokens
        self._prefill_s = prefill_s
        self._itl_s = itl_s
        self._emit_empty_role_chunk = emit_empty_role_chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._prefill_s > 0:
            await asyncio.sleep(self._prefill_s)
        if self._emit_empty_role_chunk:
            role_chunk = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}],
            }
            yield f"data: {json.dumps(role_chunk)}\n\n".encode()

        for idx, tok in enumerate(self._tokens):
            if idx > 0 and self._itl_s > 0:
                await asyncio.sleep(self._itl_s)
            chunk = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()

        final = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final)}\n\n".encode()
        yield b"data: [DONE]\n\n"


async def test_runner_sse_stream_captures_headers_and_timing() -> None:
    seen_headers: list[tuple[str, str]] = []
    seen_bodies: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        seen_headers.append(
            (request.headers.get(HEADER_POLICY, ""), request.headers.get("accept", ""))
        )
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                HEADER_REPLICA: "vllm-sim-1",
                HEADER_PREFIX_MATCH: "0.875",
            },
            stream=_AsyncSSEStream(
                ["Hello", " world", " from", " InferGrid"],
                prefill_s=0.015,
                itl_s=0.006,
                emit_empty_role_chunk=True,
            ),
        )

    samples = generate_shared_prefix_workload(
        num_requests=4,
        num_tenants=2,
        system_prompt_tokens=64,
        max_tokens=4,
        model="qwen2.5-7b-sim",
        seed=42,
    )
    transport = httpx.MockTransport(handler)
    results, summary = await run_concurrency_benchmark(
        "http://mock-router.local:8080",
        samples,
        policy="prefix-kv-aware",
        concurrency=2,
        warmup_requests=2,
        slo_ttft_ms=500.0,
        slo_tpot_ms=50.0,
        transport=transport,
    )

    # 2 warmup + 4 measured requests sent to router; only 4 measured kept in results.
    assert len(seen_headers) == 6
    assert all(pol == "prefix-kv-aware" for pol, _ in seen_headers)
    assert all(body["stream"] is True for body in seen_bodies)
    assert len(results) == 4
    assert summary.total_requests == 4
    assert summary.successful_requests == 4
    assert summary.failed_requests == 0
    assert summary.mean_predicted_prefix_ratio == pytest.approx(0.875)
    assert summary.replica_distribution == {"vllm-sim-1": 4}

    for res in results:
        assert res.ok is True
        assert res.status_code == 200
        assert res.error is None
        assert res.policy == "prefix-kv-aware"
        assert res.concurrency == 2
        assert res.replica == "vllm-sim-1"
        assert res.predicted_prefix_ratio == pytest.approx(0.875)
        assert res.output_tokens == 4
        assert res.ttft_ms is not None and res.ttft_ms >= 10.0
        assert res.tpot_ms is not None and res.tpot_ms >= 2.0
        assert res.e2e_ms is not None and res.e2e_ms >= res.ttft_ms


async def test_runner_handles_one_token_empty_stream_http_500_and_transport_error() -> None:
    call_idx = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        idx = call_idx
        call_idx += 1
        if idx == 0:
            # 1-token valid SSE stream -> tpot_ms == 0.0, ok == True
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/event-stream",
                    HEADER_REPLICA: "sim-1",
                    HEADER_PREFIX_MATCH: "1.000",
                },
                stream=_AsyncSSEStream(["OnlyOne"], prefill_s=0.005, itl_s=0.0),
            )
        if idx == 1:
            # Empty 200 SSE stream (0 content tokens) -> ok == False
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream", HEADER_REPLICA: "sim-2"},
                stream=_AsyncSSEStream([], prefill_s=0.001, itl_s=0.0),
            )
        if idx == 2:
            # HTTP 500 error -> ok == False, status_code == 500
            return httpx.Response(
                500,
                headers={"Content-Type": "application/json", HEADER_REPLICA: "sim-3"},
                content=b'{"error":{"message":"simulated fault","type":"server_error"}}',
            )
        if idx == 3:
            # Network / transport error -> ok == False, status_code == 0
            raise httpx.ConnectError("connection refused", request=request)
        # Read timeout -> ok == False, status_code == 0
        raise httpx.ReadTimeout("upstream read timed out", request=request)

    samples = generate_shared_prefix_workload(
        num_requests=5,
        num_tenants=2,
        system_prompt_tokens=32,
        max_tokens=8,
        model="qwen2.5-7b-sim",
        seed=1,
    )
    results, summary = await run_concurrency_benchmark(
        "http://mock-router.local:8080",
        samples,
        policy="round-robin",
        concurrency=1,
        warmup_requests=0,
        transport=httpx.MockTransport(handler),
    )

    assert len(results) == 5
    # 0: 1-token success
    assert results[0].ok is True
    assert results[0].output_tokens == 1
    assert results[0].tpot_ms == pytest.approx(0.0)
    # 1: empty stream failure
    assert results[1].ok is False
    assert results[1].status_code == 200
    assert results[1].error is not None and "0 output tokens" in results[1].error
    # 2: HTTP 500 failure
    assert results[2].ok is False
    assert results[2].status_code == 500
    assert results[2].error is not None and "500" in results[2].error
    # 3: network error
    assert results[3].ok is False
    assert results[3].status_code == 0
    assert results[3].error is not None and "ConnectError" in results[3].error
    # 4: read timeout
    assert results[4].ok is False
    assert results[4].status_code == 0
    assert results[4].error is not None and "ReadTimeout" in results[4].error

    assert summary.successful_requests == 1
    assert summary.failed_requests == 4
    assert summary.error_rate == pytest.approx(0.8)
    assert summary.slo_goodput_pct == pytest.approx(20.0)


async def test_runner_scheduled_arrival_mode() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/event-stream",
                HEADER_REPLICA: "sim-1",
                HEADER_PREFIX_MATCH: "0.500",
            },
            stream=_AsyncSSEStream(["a", "b"], prefill_s=0.002, itl_s=0.002),
        )

    samples = generate_shared_prefix_workload(
        num_requests=3,
        num_tenants=1,
        system_prompt_tokens=32,
        max_tokens=2,
        model="qwen2.5-7b-sim",
        seed=5,
    )
    arrivals = [0.0, 0.015, 0.030]
    results, summary = await run_scheduled_benchmark(
        "http://mock-router.local:8080",
        samples,
        arrivals,
        policy="least-queue",
        max_concurrency=4,
        workload="burst-autoscale",
        transport=httpx.MockTransport(handler),
    )

    assert len(results) == 3
    assert summary.successful_requests == 3
    assert summary.workload == "burst-autoscale"
    assert summary.duration_s >= 0.025


def test_plots_write_three_valid_non_empty_png_files(tmp_path: Path) -> None:
    results: list[RequestResult] = []
    summaries: list[RunSummary] = []

    configs = [
        ("round-robin", 4, 220.0, 120.0, 90.0),
        ("least-queue", 4, 190.0, 130.0, 95.0),
        ("prefix-kv-aware", 4, 95.0, 160.0, 100.0),
        ("round-robin", 16, 680.0, 180.0, 45.0),
        ("least-queue", 16, 560.0, 200.0, 62.5),
        ("prefix-kv-aware", 16, 210.0, 290.0, 96.0),
    ]
    for policy, conc, p99_ttft, tok_s, goodput in configs:
        for i in range(10):
            ttft = p99_ttft * (0.5 + 0.055 * i)
            results.append(
                RequestResult(
                    request_id=f"{policy}-{conc}-{i}",
                    policy=policy,
                    concurrency=conc,
                    tenant_id=f"tenant-{i % 4:02d}",
                    status_code=200,
                    ok=True,
                    ttft_ms=ttft,
                    tpot_ms=15.0,
                    e2e_ms=ttft + 240.0,
                    output_tokens=16,
                    replica=f"sim-{(i % 3) + 1}",
                    predicted_prefix_ratio=0.9 if policy == "prefix-kv-aware" else 0.3,
                    started_at_s=float(i) * 0.1,
                    finished_at_s=float(i) * 0.1 + 0.5,
                )
            )
        summaries.append(
            RunSummary(
                policy=policy,
                concurrency=conc,
                workload="shared-prefix",
                total_requests=10,
                successful_requests=10,
                failed_requests=0,
                error_rate=0.0,
                duration_s=2.0,
                throughput_rps=5.0,
                output_tokens_per_sec=tok_s,
                ttft_mean_ms=p99_ttft * 0.75,
                ttft_p50_ms=p99_ttft * 0.75,
                ttft_p95_ms=p99_ttft * 0.96,
                ttft_p99_ms=p99_ttft,
                tpot_mean_ms=15.0,
                tpot_p50_ms=15.0,
                tpot_p95_ms=15.0,
                tpot_p99_ms=15.0,
                e2e_p50_ms=p99_ttft + 200.0,
                e2e_p95_ms=p99_ttft + 230.0,
                e2e_p99_ms=p99_ttft + 240.0,
                slo_ttft_ms=500.0,
                slo_tpot_ms=50.0,
                slo_goodput_pct=goodput,
                slo_goodput_rps=5.0 * (goodput / 100.0),
                mean_predicted_prefix_ratio=0.9 if policy == "prefix-kv-aware" else 0.3,
                replica_distribution={"sim-1": 4, "sim-2": 3, "sim-3": 3},
            )
        )

    paths = generate_all_plots(summaries, results, tmp_path)
    assert set(paths.keys()) == {"pareto", "ttft_cdf", "goodput"}
    expected_names = {
        "pareto_throughput_vs_p99_ttft.png",
        "ttft_cdf_comparison.png",
        "goodput_comparison.png",
    }
    assert {p.name for p in paths.values()} == expected_names
    for p in paths.values():
        assert p.exists()
        raw = p.read_bytes()
        assert raw.startswith(PNG_MAGIC)
        assert len(raw) > 5_000

    # Verify individual plot helpers also tolerate empty inputs gracefully without crashing.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    p1 = plot_pareto_throughput_vs_p99_ttft([], empty_dir / "p.png")
    p2 = plot_ttft_cdf([], empty_dir / "c.png", slo_ttft_ms=500.0)
    p3 = plot_goodput_comparison([], empty_dir / "g.png")
    for p in (p1, p2, p3):
        assert p.exists() and p.read_bytes().startswith(PNG_MAGIC)


def test_cli_compare_writes_artifacts_and_assert_gate(tmp_path: Path) -> None:
    def _make_transport(prefix_faster: bool) -> httpx.MockTransport:
        async def handler(request: httpx.Request) -> httpx.Response:
            policy = request.headers.get(HEADER_POLICY, "round-robin")
            if prefix_faster:
                prefill = 0.004 if policy == "prefix-kv-aware" else 0.030
            else:
                prefill = 0.035 if policy == "prefix-kv-aware" else 0.004
            ratio = "0.920" if policy == "prefix-kv-aware" else "0.250"
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/event-stream",
                    HEADER_REPLICA: "sim-1",
                    HEADER_PREFIX_MATCH: ratio,
                },
                stream=_AsyncSSEStream(["tok1", "tok2", "tok3"], prefill_s=prefill, itl_s=0.002),
            )

        return httpx.MockTransport(handler)

    pass_dir = tmp_path / "compare-pass"
    rc_pass = cli_main(
        [
            "compare",
            "--base-url",
            "http://mock.local:8080",
            "--policies",
            "round-robin,prefix-kv-aware",
            "--concurrencies",
            "2,4",
            "--requests",
            "6",
            "--tenants",
            "2",
            "--system-tokens",
            "64",
            "--max-tokens",
            "3",
            "--warmup",
            "0",
            "--slo-ttft-ms",
            "200",
            "--slo-tpot-ms",
            "50",
            "--output-dir",
            str(pass_dir),
            "--assert-prefix-beats-rr",
        ],
        transport=_make_transport(prefix_faster=True),
    )
    assert rc_pass == 0
    for filename in (
        "raw.jsonl",
        "summary.json",
        "report.md",
        "pareto_throughput_vs_p99_ttft.png",
        "ttft_cdf_comparison.png",
        "goodput_comparison.png",
    ):
        path = pass_dir / filename
        assert path.exists() and path.stat().st_size > 0

    fail_dir = tmp_path / "compare-fail"
    rc_fail = cli_main(
        [
            "compare",
            "--base-url",
            "http://mock.local:8080",
            "--policies",
            "round-robin,prefix-kv-aware",
            "--concurrencies",
            "2",
            "--requests",
            "4",
            "--tenants",
            "2",
            "--system-tokens",
            "64",
            "--max-tokens",
            "3",
            "--warmup",
            "0",
            "--output-dir",
            str(fail_dir),
            "--assert-prefix-beats-rr",
        ],
        transport=_make_transport(prefix_faster=False),
    )
    assert rc_fail != 0


def test_cli_burst_writes_artifacts(tmp_path: Path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/event-stream",
                HEADER_REPLICA: "sim-1",
                HEADER_PREFIX_MATCH: "0.750",
            },
            stream=_AsyncSSEStream(["ok", "done"], prefill_s=0.002, itl_s=0.001),
        )

    out_dir = tmp_path / "burst-run"
    rc = cli_main(
        [
            "burst",
            "--base-url",
            "http://mock.local:8080",
            "--policy",
            "prefix-kv-aware",
            "--baseline-rps",
            "10",
            "--burst-rps",
            "40",
            "--baseline-s",
            "0.1",
            "--burst-s",
            "0.1",
            "--cooldown-s",
            "0.05",
            "--tenants",
            "2",
            "--system-tokens",
            "32",
            "--max-tokens",
            "2",
            "--output-dir",
            str(out_dir),
        ],
        transport=httpx.MockTransport(handler),
    )
    assert rc == 0
    assert (out_dir / "raw.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "pareto_throughput_vs_p99_ttft.png").exists()
    assert (out_dir / "ttft_cdf_comparison.png").exists()
    assert (out_dir / "goodput_comparison.png").exists()


def test_cli_validation_rejects_bad_arguments(tmp_path: Path) -> None:
    # Invalid policy name
    assert cli_main(["compare", "--policies", "bogus", "--output-dir", str(tmp_path)]) == 2
    # Missing required policy for --assert-prefix-beats-rr fails fast without network I/O
    assert (
        cli_main(
            [
                "compare",
                "--policies",
                "least-queue",
                "--assert-prefix-beats-rr",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 2
    )
    # Non-positive concurrency
    assert cli_main(["compare", "--concurrencies", "0", "--output-dir", str(tmp_path)]) == 2
    # Non-HTTP URL
    assert cli_main(["compare", "--base-url", "ftp://bad", "--output-dir", str(tmp_path)]) == 2
    # Non-positive SLO threshold
    assert cli_main(["compare", "--slo-ttft-ms", "0", "--output-dir", str(tmp_path)]) == 2

