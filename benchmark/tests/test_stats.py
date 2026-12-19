"""Unit tests for infergrid_bench.stats metrics, percentiles, SLO goodput, and reports."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from infergrid_bench.stats import (
    RequestResult,
    RunSummary,
    meets_slo,
    percentile,
    render_markdown_report,
    summarize_results,
    write_raw_jsonl,
    write_summary_json,
)


def _make_result(
    request_id: str,
    *,
    policy: str = "prefix-kv-aware",
    concurrency: int = 4,
    tenant_id: str = "tenant-00",
    status_code: int = 200,
    ok: bool = True,
    error: str | None = None,
    ttft_ms: float | None = 100.0,
    tpot_ms: float | None = 20.0,
    e2e_ms: float | None = 700.0,
    output_tokens: int = 31,
    replica: str | None = "sim-1",
    predicted_prefix_ratio: float | None = 0.85,
    started_at_s: float = 0.0,
    finished_at_s: float = 1.0,
) -> RequestResult:
    return RequestResult(
        request_id=request_id,
        policy=policy,
        concurrency=concurrency,
        tenant_id=tenant_id,
        status_code=status_code,
        ok=ok,
        error=error,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_ms=e2e_ms,
        output_tokens=output_tokens,
        replica=replica,
        predicted_prefix_ratio=predicted_prefix_ratio,
        started_at_s=started_at_s,
        finished_at_s=finished_at_s,
    )


def test_percentile_linear_interpolation() -> None:
    assert percentile([], 50.0) is None
    assert percentile([42.0], 99.0) == pytest.approx(42.0)

    # Unsorted input; linear interpolation matches NumPy default method="linear".
    values = [40.0, 10.0, 30.0, 20.0]
    assert percentile(values, 0.0) == pytest.approx(10.0)
    assert percentile(values, 25.0) == pytest.approx(17.5)
    assert percentile(values, 50.0) == pytest.approx(25.0)
    assert percentile(values, 75.0) == pytest.approx(32.5)
    assert percentile(values, 95.0) == pytest.approx(38.5)
    assert percentile(values, 99.0) == pytest.approx(39.7)
    assert percentile(values, 100.0) == pytest.approx(40.0)

    with pytest.raises(ValueError):
        percentile(values, -1.0)
    with pytest.raises(ValueError):
        percentile(values, 100.1)
    with pytest.raises(ValueError):
        percentile(values, math.nan)
    with pytest.raises(ValueError):
        percentile([1.0, math.nan, 3.0], 50.0)


def test_percentile_and_summary_metrics() -> None:
    # 5 requests spanning [10.0, 15.0] -> duration = 5.0s: 4 succeeded, 1 failed.
    results = [
        _make_result(
            "req-0",
            ttft_ms=100.0,
            tpot_ms=10.0,
            e2e_ms=400.0,
            output_tokens=30,
            replica="sim-1",
            predicted_prefix_ratio=0.90,
            started_at_s=10.0,
            finished_at_s=11.0,
        ),
        _make_result(
            "req-1",
            ttft_ms=200.0,
            tpot_ms=20.0,
            e2e_ms=800.0,
            output_tokens=30,
            replica="sim-2",
            predicted_prefix_ratio=0.50,
            started_at_s=11.0,
            finished_at_s=12.0,
        ),
        _make_result(
            "req-2",
            ttft_ms=300.0,
            tpot_ms=30.0,
            e2e_ms=1200.0,
            output_tokens=40,
            replica="sim-1",
            predicted_prefix_ratio=0.80,
            started_at_s=12.0,
            finished_at_s=13.5,
        ),
        _make_result(
            "req-3",
            ttft_ms=400.0,
            tpot_ms=40.0,
            e2e_ms=1600.0,
            output_tokens=50,
            replica="sim-3",
            predicted_prefix_ratio=1.00,
            started_at_s=13.0,
            finished_at_s=15.0,
        ),
        _make_result(
            "req-4",
            status_code=500,
            ok=False,
            error="HTTP 500: injected fault",
            ttft_ms=None,
            tpot_ms=None,
            e2e_ms=50.0,
            output_tokens=0,
            replica="sim-2",
            predicted_prefix_ratio=0.10,
            started_at_s=13.5,
            finished_at_s=14.0,
        ),
    ]

    summary = summarize_results(
        results,
        policy="prefix-kv-aware",
        concurrency=4,
        workload="shared-prefix",
        slo_ttft_ms=500.0,
        slo_tpot_ms=50.0,
    )

    assert isinstance(summary, RunSummary)
    assert summary.total_requests == 5
    assert summary.successful_requests == 4
    assert summary.failed_requests == 1
    assert summary.error_rate == pytest.approx(0.2)
    assert summary.duration_s == pytest.approx(5.0)
    # Only successful requests contribute to throughput & output tokens/s.
    assert summary.throughput_rps == pytest.approx(4 / 5.0)
    assert summary.output_tokens_per_sec == pytest.approx((30 + 30 + 40 + 50) / 5.0)

    # TTFT over [100, 200, 300, 400]
    assert summary.ttft_mean_ms == pytest.approx(250.0)
    assert summary.ttft_p50_ms == pytest.approx(250.0)
    assert summary.ttft_p95_ms == pytest.approx(385.0)
    assert summary.ttft_p99_ms == pytest.approx(397.0)

    # TPOT over [10, 20, 30, 40]
    assert summary.tpot_mean_ms == pytest.approx(25.0)
    assert summary.tpot_p50_ms == pytest.approx(25.0)
    assert summary.tpot_p95_ms == pytest.approx(38.5)
    assert summary.tpot_p99_ms == pytest.approx(39.7)

    # E2E over [400, 800, 1200, 1600]
    assert summary.e2e_p50_ms == pytest.approx(1000.0)
    assert summary.e2e_p95_ms == pytest.approx(1540.0)
    assert summary.e2e_p99_ms == pytest.approx(1588.0)

    # Mean predicted prefix ratio over successful requests: (0.9 + 0.5 + 0.8 + 1.0) / 4 = 0.8
    assert summary.mean_predicted_prefix_ratio == pytest.approx(0.8)
    assert summary.replica_distribution == {"sim-1": 2, "sim-2": 2, "sim-3": 1}


def test_slo_goodput_calculation() -> None:
    # 8 total requests over 4.0s duration:
    # 1. Exact boundary pass (ttft==500, tpot==50) -> PASS
    # 2. Well inside SLO -> PASS
    # 3. 1-token response with tpot_ms=None -> PASS
    # 4. 1-token response with tpot_ms=0.0 -> PASS
    # 5. TTFT fail (500.1 > 500) -> FAIL
    # 6. TPOT fail (50.1 > 50) -> FAIL
    # 7. HTTP 500 error (even if latency numbers were populated) -> FAIL (penalizes denominator!)
    # 8. ok=True but missing ttft_ms=None -> FAIL
    results = [
        _make_result("ok-boundary", ttft_ms=500.0, tpot_ms=50.0, output_tokens=16),
        _make_result("ok-fast", ttft_ms=120.0, tpot_ms=15.0, output_tokens=32),
        _make_result("ok-1tok-none", ttft_ms=150.0, tpot_ms=None, output_tokens=1),
        _make_result("ok-1tok-zero", ttft_ms=180.0, tpot_ms=0.0, output_tokens=1),
        _make_result("fail-ttft", ttft_ms=500.1, tpot_ms=15.0, output_tokens=32),
        _make_result("fail-tpot", ttft_ms=120.0, tpot_ms=50.1, output_tokens=32),
        _make_result(
            "fail-http",
            ok=False,
            status_code=503,
            error="HTTP 503",
            ttft_ms=50.0,
            tpot_ms=10.0,
            output_tokens=0,
        ),
        _make_result("fail-missing-ttft", ok=True, ttft_ms=None, tpot_ms=10.0, output_tokens=0),
        _make_result(
            "fail-missing-tpot-multi",
            ok=True,
            ttft_ms=100.0,
            tpot_ms=None,
            output_tokens=8,
        ),
    ]

    verdicts = [meets_slo(r, slo_ttft_ms=500.0, slo_tpot_ms=50.0) for r in results]
    assert verdicts == [True, True, True, True, False, False, False, False, False]

    summary = summarize_results(
        results,
        policy="round-robin",
        concurrency=8,
        slo_ttft_ms=500.0,
        slo_tpot_ms=50.0,
        duration_s=4.0,
    )
    # 4 of 9 total requests meet SLO -> 44.444...% and 1.0 req/s goodput.
    assert summary.slo_goodput_pct == pytest.approx(100.0 * 4 / 9)
    assert summary.slo_goodput_rps == pytest.approx(1.0)
    assert summary.failed_requests == 1


def test_summarize_results_empty_and_all_failed() -> None:
    empty = summarize_results([], policy="round-robin", concurrency=4)
    assert empty.total_requests == 0
    assert empty.error_rate == 0.0
    assert empty.throughput_rps == 0.0
    assert empty.slo_goodput_pct == 0.0
    assert empty.ttft_p99_ms is None
    assert empty.replica_distribution == {}

    all_failed = [
        _make_result(
            "err-1",
            ok=False,
            status_code=503,
            error="HTTP 503",
            ttft_ms=None,
            tpot_ms=None,
            output_tokens=0,
            replica=None,
            predicted_prefix_ratio=None,
        )
    ]
    failed_summary = summarize_results(
        all_failed, policy="least-queue", concurrency=4, duration_s=2.0
    )
    assert failed_summary.total_requests == 1
    assert failed_summary.successful_requests == 0
    assert failed_summary.failed_requests == 1
    assert failed_summary.error_rate == pytest.approx(1.0)
    assert failed_summary.slo_goodput_pct == pytest.approx(0.0)
    assert failed_summary.slo_goodput_rps == pytest.approx(0.0)
    assert failed_summary.ttft_p50_ms is None
    assert failed_summary.tpot_p50_ms is None
    assert failed_summary.mean_predicted_prefix_ratio is None


def test_render_markdown_report_and_serialization(tmp_path: Path) -> None:
    rr = RunSummary(
        policy="round-robin",
        concurrency=16,
        workload="shared-prefix",
        total_requests=48,
        successful_requests=48,
        failed_requests=0,
        error_rate=0.0,
        duration_s=10.0,
        throughput_rps=4.8,
        output_tokens_per_sec=153.6,
        ttft_mean_ms=420.0,
        ttft_p50_ms=410.0,
        ttft_p95_ms=610.0,
        ttft_p99_ms=650.0,
        tpot_mean_ms=22.0,
        tpot_p50_ms=21.0,
        tpot_p95_ms=28.0,
        tpot_p99_ms=30.0,
        e2e_p50_ms=1100.0,
        e2e_p95_ms=1500.0,
        e2e_p99_ms=1600.0,
        slo_ttft_ms=500.0,
        slo_tpot_ms=50.0,
        slo_goodput_pct=62.5,
        slo_goodput_rps=3.0,
        mean_predicted_prefix_ratio=0.25,
        replica_distribution={"sim-1": 16, "sim-2": 16, "sim-3": 16},
    )
    lq = rr.model_copy(
        update={
            "policy": "least-queue",
            "ttft_p99_ms": 580.0,
            "slo_goodput_pct": 75.0,
            "slo_goodput_rps": 3.6,
            "output_tokens_per_sec": 170.0,
        }
    )
    pkv = rr.model_copy(
        update={
            "policy": "prefix-kv-aware",
            "ttft_p99_ms": 260.0,
            "slo_goodput_pct": 95.8,
            "slo_goodput_rps": 4.6,
            "output_tokens_per_sec": 210.0,
            "mean_predicted_prefix_ratio": 0.91,
            "replica_distribution": {"sim-1": 17, "sim-2": 15, "sim-3": 16},
        }
    )

    md = render_markdown_report([pkv, rr, lq], title="Local 3-Replica Comparison")
    assert "# Local 3-Replica Comparison" in md
    assert "round-robin" in md
    assert "least-queue" in md
    assert "prefix-kv-aware" in md
    # Verify relative delta table comparing prefix-kv-aware vs round-robin and least-queue.
    assert "Relative Impact" in md
    # (260 - 650) / 650 = -60.0%
    assert "-60.0%" in md
    # 95.8 - 62.5 = +33.3 pp
    assert "+33.3 pp" in md
    # (260 - 580) / 580 = -55.2%
    assert "-55.2%" in md

    # Empty summaries render cleanly without raising.
    assert "No benchmark runs recorded" in render_markdown_report([])

    # Verify JSONL & JSON persistence helpers.
    raw_path = tmp_path / "raw.jsonl"
    summary_path = tmp_path / "summary.json"
    sample_res = _make_result("req-0")
    write_raw_jsonl(raw_path, [sample_res])
    write_summary_json(summary_path, [rr, pkv])

    lines = raw_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert RequestResult.model_validate_json(lines[0]) == sample_res

    loaded_summaries = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(loaded_summaries) == 2
    assert loaded_summaries[0]["policy"] == "round-robin"
    assert loaded_summaries[1]["policy"] == "prefix-kv-aware"
