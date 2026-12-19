"""Metrics aggregation, linear-interpolation percentiles, SLO goodput, and Markdown reports."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

POLICY_DISPLAY_ORDER: dict[str, int] = {
    "round-robin": 0,
    "least-queue": 1,
    "prefix-kv-aware": 2,
}


class RequestResult(BaseModel):
    """Per-request timing, routing, and outcome record captured by the async SSE runner."""

    request_id: str
    policy: str
    concurrency: int = Field(ge=1)
    tenant_id: str = ""
    status_code: int = 0
    ok: bool
    error: str | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float | None = None
    output_tokens: int = Field(default=0, ge=0)
    replica: str | None = None
    predicted_prefix_ratio: float | None = None
    started_at_s: float
    finished_at_s: float


class RunSummary(BaseModel):
    """Aggregated latency, throughput, prefix-affinity, and SLO goodput metrics for one run."""

    policy: str
    concurrency: int = Field(ge=1)
    workload: str
    total_requests: int = Field(ge=0)
    successful_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    error_rate: float = Field(ge=0.0, le=1.0)
    duration_s: float = Field(ge=0.0)
    throughput_rps: float = Field(ge=0.0)
    output_tokens_per_sec: float = Field(ge=0.0)
    ttft_mean_ms: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    ttft_p99_ms: float | None = None
    tpot_mean_ms: float | None = None
    tpot_p50_ms: float | None = None
    tpot_p95_ms: float | None = None
    tpot_p99_ms: float | None = None
    e2e_p50_ms: float | None = None
    e2e_p95_ms: float | None = None
    e2e_p99_ms: float | None = None
    slo_ttft_ms: float = Field(gt=0.0)
    slo_tpot_ms: float = Field(gt=0.0)
    slo_goodput_pct: float = Field(ge=0.0, le=100.0)
    slo_goodput_rps: float = Field(ge=0.0)
    mean_predicted_prefix_ratio: float | None = None
    replica_distribution: dict[str, int] = Field(default_factory=dict)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Compute the q-th percentile (0..100) using linear interpolation (NumPy ``linear`` method).

    Returns ``None`` when ``values`` is empty. Raises ``ValueError`` if ``q`` is outside
    ``[0, 100]`` or non-finite.
    """
    if not math.isfinite(q) or q < 0.0 or q > 100.0:
        raise ValueError(f"percentile q must be finite and in [0, 100], got {q!r}")
    if not values:
        return None
    ordered: list[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"percentile values must be finite, got {v!r}")
        ordered.append(fv)
    ordered.sort()
    if len(ordered) == 1:
        return ordered[0]
    idx = (q / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def meets_slo(result: RequestResult, slo_ttft_ms: float, slo_tpot_ms: float) -> bool:
    """Return True iff a request succeeded and satisfied both TTFT and TPOT SLO thresholds.

    Single-token responses where inter-token latency is undefined (``tpot_ms is None`` with
    ``output_tokens <= 1``) satisfy the TPOT check automatically so short completions are not
    falsely penalized.
    """
    if not result.ok or result.ttft_ms is None:
        return False
    if result.ttft_ms > slo_ttft_ms:
        return False
    if result.tpot_ms is None:
        return result.output_tokens <= 1
    return result.tpot_ms <= slo_tpot_ms


def summarize_results(
    results: Sequence[RequestResult],
    *,
    policy: str,
    concurrency: int,
    workload: str = "shared-prefix",
    slo_ttft_ms: float = 500.0,
    slo_tpot_ms: float = 50.0,
    duration_s: float | None = None,
) -> RunSummary:
    """Aggregate per-request observations into a :class:`RunSummary` with SLO goodput."""
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if not math.isfinite(slo_ttft_ms) or slo_ttft_ms <= 0.0:
        raise ValueError(f"slo_ttft_ms must be > 0, got {slo_ttft_ms}")
    if not math.isfinite(slo_tpot_ms) or slo_tpot_ms <= 0.0:
        raise ValueError(f"slo_tpot_ms must be > 0, got {slo_tpot_ms}")
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s < 0.0):
        raise ValueError(f"duration_s must be finite and >= 0, got {duration_s}")

    total_requests = len(results)
    successful = [r for r in results if r.ok]
    successful_requests = len(successful)
    failed_requests = total_requests - successful_requests
    error_rate = (failed_requests / total_requests) if total_requests > 0 else 0.0

    if duration_s is not None:
        eff_duration = duration_s
    elif results:
        span = max(r.finished_at_s for r in results) - min(r.started_at_s for r in results)
        eff_duration = max(span, 0.0)
    else:
        eff_duration = 0.0

    total_output_tokens = sum(r.output_tokens for r in successful)
    if eff_duration > 0.0:
        throughput_rps = successful_requests / eff_duration
        output_tokens_per_sec = total_output_tokens / eff_duration
    else:
        throughput_rps = 0.0
        output_tokens_per_sec = 0.0

    ttfts = [r.ttft_ms for r in successful if r.ttft_ms is not None]
    tpots = [r.tpot_ms for r in successful if r.tpot_ms is not None]
    e2es = [r.e2e_ms for r in successful if r.e2e_ms is not None]
    prefix_ratios = [
        r.predicted_prefix_ratio for r in successful if r.predicted_prefix_ratio is not None
    ]

    slo_met = sum(1 for r in results if meets_slo(r, slo_ttft_ms, slo_tpot_ms))
    slo_goodput_pct = (100.0 * slo_met / total_requests) if total_requests > 0 else 0.0
    slo_goodput_rps = (slo_met / eff_duration) if eff_duration > 0.0 else 0.0

    replica_counts = Counter(r.replica for r in results if r.replica)
    replica_distribution = {k: replica_counts[k] for k in sorted(replica_counts)}

    return RunSummary(
        policy=policy,
        concurrency=concurrency,
        workload=workload,
        total_requests=total_requests,
        successful_requests=successful_requests,
        failed_requests=failed_requests,
        error_rate=error_rate,
        duration_s=eff_duration,
        throughput_rps=throughput_rps,
        output_tokens_per_sec=output_tokens_per_sec,
        ttft_mean_ms=(sum(ttfts) / len(ttfts)) if ttfts else None,
        ttft_p50_ms=percentile(ttfts, 50.0),
        ttft_p95_ms=percentile(ttfts, 95.0),
        ttft_p99_ms=percentile(ttfts, 99.0),
        tpot_mean_ms=(sum(tpots) / len(tpots)) if tpots else None,
        tpot_p50_ms=percentile(tpots, 50.0),
        tpot_p95_ms=percentile(tpots, 95.0),
        tpot_p99_ms=percentile(tpots, 99.0),
        e2e_p50_ms=percentile(e2es, 50.0),
        e2e_p95_ms=percentile(e2es, 95.0),
        e2e_p99_ms=percentile(e2es, 99.0),
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
        slo_goodput_pct=slo_goodput_pct,
        slo_goodput_rps=slo_goodput_rps,
        mean_predicted_prefix_ratio=(
            (sum(prefix_ratios) / len(prefix_ratios)) if prefix_ratios else None
        ),
        replica_distribution=replica_distribution,
    )


def _policy_sort_key(policy: str) -> tuple[int, str]:
    return (POLICY_DISPLAY_ORDER.get(policy, 99), policy)


def _fmt_opt(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "-"
    return f"{value:.{decimals}f}"


def _fmt_rel_delta(candidate: float | None, baseline: float | None) -> str:
    if candidate is None or baseline is None or baseline == 0.0:
        return "N/A"
    pct = ((candidate - baseline) / baseline) * 100.0
    return f"{pct:+.1f}%"


def render_markdown_report(
    summaries: Sequence[RunSummary],
    title: str = "InferGrid Benchmark Report",
) -> str:
    """Render a crisp GitHub-Flavored Markdown report comparing policies across concurrencies."""
    lines: list[str] = [f"# {title}", ""]
    if not summaries:
        lines.append("No benchmark runs recorded.")
        lines.append("")
        return "\n".join(lines)

    ordered = sorted(summaries, key=lambda s: (s.concurrency, _policy_sort_key(s.policy)))
    first = ordered[0]
    workloads = sorted({s.workload for s in ordered})
    lines.append(
        f"**Workload:** `{', '.join(workloads)}` | "
        f"**SLO Targets:** `TTFT <= {first.slo_ttft_ms:.0f} ms` AND "
        f"`TPOT <= {first.slo_tpot_ms:.0f} ms`"
    )
    lines.append("")
    lines.append("## Policy Comparison Summary")
    lines.append("")
    lines.append(
        "| Concurrency | Policy | OK / Total | Error % | Output tok/s | "
        "TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | TPOT p95 (ms) | "
        "E2E p99 (ms) | Pred Prefix | SLO Goodput (%) | Goodput (req/s) |"
    )
    lines.append(
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for s in ordered:
        lines.append(
            f"| {s.concurrency} | `{s.policy}` | "
            f"{s.successful_requests}/{s.total_requests} | {s.error_rate * 100.0:.1f}% | "
            f"{s.output_tokens_per_sec:.1f} | {_fmt_opt(s.ttft_p50_ms)} | "
            f"{_fmt_opt(s.ttft_p95_ms)} | {_fmt_opt(s.ttft_p99_ms)} | "
            f"{_fmt_opt(s.tpot_p95_ms)} | {_fmt_opt(s.e2e_p99_ms)} | "
            f"{_fmt_opt(s.mean_predicted_prefix_ratio, 2)} | "
            f"{s.slo_goodput_pct:.1f}% | {s.slo_goodput_rps:.2f} |"
        )

    # Relative deltas: prefix-kv-aware vs round-robin and least-queue at each concurrency.
    by_conc: dict[int, dict[str, RunSummary]] = {}
    for s in ordered:
        by_conc.setdefault(s.concurrency, {})[s.policy] = s

    delta_rows: list[str] = []
    for conc in sorted(by_conc):
        policies = by_conc[conc]
        pkv = policies.get("prefix-kv-aware")
        if pkv is None:
            continue
        for base_name in ("round-robin", "least-queue"):
            base = policies.get(base_name)
            if base is None:
                continue
            ttft_delta = _fmt_rel_delta(pkv.ttft_p99_ms, base.ttft_p99_ms)
            goodput_pp = pkv.slo_goodput_pct - base.slo_goodput_pct
            goodput_rps_delta = _fmt_rel_delta(pkv.slo_goodput_rps, base.slo_goodput_rps)
            tok_delta = _fmt_rel_delta(pkv.output_tokens_per_sec, base.output_tokens_per_sec)
            delta_rows.append(
                f"| {conc} | vs `{base_name}` | {ttft_delta} | "
                f"{goodput_pp:+.1f} pp | {goodput_rps_delta} | {tok_delta} |"
            )

    if delta_rows:
        lines.extend(
            [
                "",
                "## Relative Impact: `prefix-kv-aware` vs. Baselines",
                "",
                "_Negative p99 TTFT delta indicates lower tail latency (faster); "
                "positive goodput and output tok/s deltas indicate higher useful capacity._",
                "",
                "| Concurrency | Baseline | p99 TTFT Delta | SLO Goodput Delta | "
                "Goodput RPS Delta | Output tok/s Delta |",
                "| ---: | :--- | ---: | ---: | ---: | ---: |",
                *delta_rows,
            ]
        )

    replica_rows: list[str] = []
    for s in ordered:
        if not s.replica_distribution:
            continue
        dist_str = ", ".join(f"`{rid}`: {cnt}" for rid, cnt in s.replica_distribution.items())
        replica_rows.append(f"| {s.concurrency} | `{s.policy}` | {dist_str} |")

    if replica_rows:
        lines.extend(
            [
                "",
                "## Replica Request Distribution",
                "",
                "| Concurrency | Policy | Requests per Replica |",
                "| ---: | :--- | :--- |",
                *replica_rows,
            ]
        )

    lines.append("")
    return "\n".join(lines)


def write_raw_jsonl(path: Path, results: Sequence[RequestResult]) -> None:
    """Persist per-request results as newline-delimited JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for result in results:
            fh.write(result.model_dump_json())
            fh.write("\n")


def write_summary_json(path: Path, summaries: Sequence[RunSummary]) -> None:
    """Persist run summaries as pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [s.model_dump(mode="json") for s in summaries]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
