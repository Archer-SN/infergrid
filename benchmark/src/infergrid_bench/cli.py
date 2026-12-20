"""Command-line interface (``infergrid-bench``) for policy comparison and burst sweeps."""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
from rich.console import Console
from rich.table import Table

from infergrid_bench.plots import generate_all_plots
from infergrid_bench.runner import run_concurrency_benchmark, run_scheduled_benchmark
from infergrid_bench.stats import (
    RequestResult,
    RunSummary,
    render_markdown_report,
    write_raw_jsonl,
    write_summary_json,
)
from infergrid_bench.workloads import (
    expected_prefix_sharing_ratio,
    generate_burst_schedule,
    generate_shared_prefix_workload,
)

VALID_POLICIES: tuple[str, ...] = ("round-robin", "least-queue", "prefix-kv-aware")


def _parse_policies(raw: str) -> list[str]:
    policies = [item.strip() for item in raw.split(",") if item.strip()]
    if not policies:
        raise ValueError("--policies must specify at least one policy")
    invalid = [p for p in policies if p not in VALID_POLICIES]
    if invalid:
        raise ValueError(
            f"invalid policies {invalid}; valid values: {', '.join(VALID_POLICIES)}"
        )
    # Preserve order while deduplicating.
    return list(dict.fromkeys(policies))


def _parse_concurrencies(raw: str) -> list[int]:
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        raise ValueError("--concurrencies must specify at least one positive integer")
    parsed: list[int] = []
    for item in items:
        try:
            val = int(item)
        except ValueError as exc:
            raise ValueError(f"invalid concurrency value {item!r}: expected integer") from exc
        if val < 1:
            raise ValueError(f"concurrency must be >= 1, got {val}")
        parsed.append(val)
    return list(dict.fromkeys(parsed))


def _fmt_ms(val: float | None) -> str:
    return f"{val:.1f}" if val is not None else "-"


def _render_rich_summary(console: Console, summaries: Sequence[RunSummary]) -> None:
    table = Table(title="InferGrid Benchmark Summary", show_lines=False)
    table.add_column("Conc", justify="right", style="cyan")
    table.add_column("Policy", style="bold")
    table.add_column("OK/Total", justify="right")
    table.add_column("Out tok/s", justify="right")
    table.add_column("TTFT p50 (ms)", justify="right")
    table.add_column("TTFT p99 (ms)", justify="right", style="yellow")
    table.add_column("TPOT p95 (ms)", justify="right")
    table.add_column("Prefix Match", justify="right")
    table.add_column("SLO Goodput", justify="right", style="green")

    for s in summaries:
        prefix_str = (
            f"{s.mean_predicted_prefix_ratio:.2f}"
            if s.mean_predicted_prefix_ratio is not None
            else "-"
        )
        table.add_row(
            str(s.concurrency),
            s.policy,
            f"{s.successful_requests}/{s.total_requests}",
            f"{s.output_tokens_per_sec:.1f}",
            _fmt_ms(s.ttft_p50_ms),
            _fmt_ms(s.ttft_p99_ms),
            _fmt_ms(s.tpot_p95_ms),
            prefix_str,
            f"{s.slo_goodput_pct:.1f}% ({s.slo_goodput_rps:.2f} rps)",
        )
    console.print(table)


def _persist_artifacts(
    output_dir: Path,
    results: Sequence[RequestResult],
    summaries: Sequence[RunSummary],
    *,
    title: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw.jsonl"
    summary_path = output_dir / "summary.json"
    report_path = output_dir / "report.md"

    write_raw_jsonl(raw_path, results)
    write_summary_json(summary_path, summaries)
    report_path.write_text(render_markdown_report(summaries, title=title), encoding="utf-8")
    plot_paths = generate_all_plots(summaries, results, output_dir)
    return {
        "raw": raw_path,
        "summary": summary_path,
        "report": report_path,
        **plot_paths,
    }


def _check_prefix_beats_rr(
    summaries: Sequence[RunSummary],
    console: Console,
) -> bool:
    if not summaries:
        console.print("[red]Assertion failed: no benchmark summaries recorded.[/red]")
        return False
    peak_conc = max(s.concurrency for s in summaries)
    by_policy = {s.policy: s for s in summaries if s.concurrency == peak_conc}
    pkv = by_policy.get("prefix-kv-aware")
    rr = by_policy.get("round-robin")

    if pkv is None or rr is None:
        console.print(
            "[red]Assertion failed: both 'prefix-kv-aware' and 'round-robin' must be included "
            "in --policies when using --assert-prefix-beats-rr.[/red]"
        )
        return False
    if pkv.ttft_p99_ms is None or rr.ttft_p99_ms is None:
        console.print(
            f"[red]Assertion failed: missing p99 TTFT at concurrency={peak_conc} "
            f"(prefix-kv-aware={pkv.ttft_p99_ms}, round-robin={rr.ttft_p99_ms}).[/red]"
        )
        return False

    if pkv.ttft_p99_ms < rr.ttft_p99_ms:
        reduction_pct = ((rr.ttft_p99_ms - pkv.ttft_p99_ms) / rr.ttft_p99_ms) * 100.0
        console.print(
            f"[green]PASS (--assert-prefix-beats-rr at c={peak_conc}): "
            f"prefix-kv-aware p99 TTFT {pkv.ttft_p99_ms:.1f} ms < "
            f"round-robin {rr.ttft_p99_ms:.1f} ms (-{reduction_pct:.1f}%).[/green]"
        )
        return True

    console.print(
        f"[red]FAIL (--assert-prefix-beats-rr at c={peak_conc}): "
        f"prefix-kv-aware p99 TTFT {pkv.ttft_p99_ms:.1f} ms >= "
        f"round-robin {rr.ttft_p99_ms:.1f} ms.[/red]"
    )
    return False


def build_parser() -> argparse.ArgumentParser:
    """Build the ``infergrid-bench`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="infergrid-bench",
        description="InferGrid async OpenAI SSE benchmarking and Pareto analysis suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand: compare
    cmp_p = sub.add_parser(
        "compare",
        help="Sweep routing policies across concurrency levels on a shared-prefix workload.",
    )
    cmp_p.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Router or vLLM OpenAI base URL (default: http://127.0.0.1:8080).",
    )
    cmp_p.add_argument(
        "--policies",
        default="round-robin,least-queue,prefix-kv-aware",
        help="Comma-separated routing policies to sweep.",
    )
    cmp_p.add_argument(
        "--concurrencies",
        default="4,8,16",
        help="Comma-separated concurrency levels to sweep (default: 4,8,16).",
    )
    cmp_p.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct-AWQ",
        help="Model ID sent in OpenAI request payloads.",
    )
    cmp_p.add_argument(
        "--requests",
        type=int,
        default=48,
        help="Measured requests per (policy, concurrency) run (default: 48).",
    )
    cmp_p.add_argument(
        "--tenants",
        type=int,
        default=8,
        help="Distinct multi-tenant shared system prompts (default: 8).",
    )
    cmp_p.add_argument(
        "--system-tokens",
        type=int,
        default=1024,
        help="Approximate token length per tenant system prompt (~4 bytes/token).",
    )
    cmp_p.add_argument(
        "--max-tokens",
        type=int,
        default=32,
        help="Maximum output tokens requested per completion (default: 32).",
    )
    cmp_p.add_argument(
        "--zipf-skew",
        type=float,
        default=0.0,
        help="Zipf skew exponent over tenants (0.0 = uniform, >0 = hot-tenant skew).",
    )
    cmp_p.add_argument(
        "--slo-ttft-ms",
        type=float,
        default=500.0,
        help="SLO Time-To-First-Token threshold in milliseconds (default: 500).",
    )
    cmp_p.add_argument(
        "--slo-tpot-ms",
        type=float,
        default=50.0,
        help="SLO Time-Per-Output-Token threshold in milliseconds (default: 50).",
    )
    cmp_p.add_argument(
        "--warmup",
        type=int,
        default=4,
        help="Warmup requests per run excluded from stats (0 disables warmup).",
    )
    cmp_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for workload generation (default: 42).",
    )
    cmp_p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/latest"),
        help="Directory for raw.jsonl, summary.json, report.md, and PNG charts.",
    )
    cmp_p.add_argument(
        "--assert-prefix-beats-rr",
        action="store_true",
        help="Exit non-zero if prefix-kv-aware does not beat round-robin on p99 TTFT at peak c.",
    )
    cmp_p.add_argument(
        "--no-isolate-prefixes",
        action="store_true",
        help=(
            "Reuse identical prompt bytes across (concurrency, policy) cells instead of "
            "namespacing each cell to prevent cross-policy KV-cache bleed."
        ),
    )

    # Subcommand: burst
    burst_p = sub.add_parser(
        "burst",
        help="Run step-function baseline -> burst -> cooldown load to exercise KEDA autoscaling.",
    )
    burst_p.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Router or vLLM OpenAI base URL (default: http://127.0.0.1:8080).",
    )
    burst_p.add_argument(
        "--policy",
        default="prefix-kv-aware",
        choices=VALID_POLICIES,
        help="Routing policy sent via X-InferGrid-Policy (default: prefix-kv-aware).",
    )
    burst_p.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct-AWQ",
        help="Model ID sent in OpenAI request payloads.",
    )
    burst_p.add_argument("--baseline-rps", type=float, default=2.0, help="Baseline RPS.")
    burst_p.add_argument("--burst-rps", type=float, default=12.0, help="Burst phase RPS.")
    burst_p.add_argument(
        "--baseline-s", type=float, default=15.0, help="Baseline duration (seconds)."
    )
    burst_p.add_argument("--burst-s", type=float, default=30.0, help="Burst duration (seconds).")
    burst_p.add_argument(
        "--cooldown-s", type=float, default=20.0, help="Cooldown duration (seconds)."
    )
    burst_p.add_argument("--tenants", type=int, default=8, help="Distinct tenant system prompts.")
    burst_p.add_argument(
        "--system-tokens", type=int, default=1024, help="System prompt token budget per tenant."
    )
    burst_p.add_argument("--max-tokens", type=int, default=32, help="Max output tokens.")
    burst_p.add_argument("--zipf-skew", type=float, default=0.0, help="Tenant Zipf skew.")
    burst_p.add_argument(
        "--max-concurrency",
        type=int,
        default=64,
        help="Client-side in-flight request safety cap (default: 64).",
    )
    burst_p.add_argument("--slo-ttft-ms", type=float, default=500.0, help="TTFT SLO (ms).")
    burst_p.add_argument("--slo-tpot-ms", type=float, default=50.0, help="TPOT SLO (ms).")
    burst_p.add_argument("--warmup", type=int, default=0, help="Optional warmup requests.")
    burst_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    burst_p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/burst"),
        help="Output artifact directory (default: results/burst).",
    )

    return parser


def _validate_common_args(args: argparse.Namespace) -> None:
    base_url = str(args.base_url).strip()
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"--base-url must start with http:// or https://, got {args.base_url!r}")
    if not math.isfinite(args.slo_ttft_ms) or args.slo_ttft_ms <= 0.0:
        raise ValueError(f"--slo-ttft-ms must be > 0, got {args.slo_ttft_ms}")
    if not math.isfinite(args.slo_tpot_ms) or args.slo_tpot_ms <= 0.0:
        raise ValueError(f"--slo-tpot-ms must be > 0, got {args.slo_tpot_ms}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")


async def _run_compare(
    args: argparse.Namespace,
    console: Console,
    *,
    transport: httpx.AsyncBaseTransport | None,
) -> int:
    _validate_common_args(args)
    policies = _parse_policies(args.policies)
    concurrencies = _parse_concurrencies(args.concurrencies)
    if args.assert_prefix_beats_rr and (
        "prefix-kv-aware" not in policies or "round-robin" not in policies
    ):
        raise ValueError(
            "--assert-prefix-beats-rr requires both 'prefix-kv-aware' and 'round-robin' "
            "in --policies"
        )

    theo_ratio = expected_prefix_sharing_ratio(
        num_requests=args.requests,
        num_tenants=args.tenants,
        system_prompt_tokens=args.system_tokens,
        zipf_skew=args.zipf_skew,
    )
    isolate = not args.no_isolate_prefixes
    console.print(
        f"[bold]InferGrid Compare[/bold] target={args.base_url} requests={args.requests} "
        f"tenants={args.tenants} sys_tokens={args.system_tokens} "
        f"zipf={args.zipf_skew:.2f} isolate_prefixes={isolate} "
        f"theoretical_prefix_reuse={theo_ratio:.2%}"
    )

    all_results: list[RequestResult] = []
    summaries: list[RunSummary] = []

    for conc in concurrencies:
        for policy in policies:
            # Namespace each (concurrency, policy) cell at byte 0 while holding the RNG seed
            # constant so every policy sees the exact same tenant sequence without inheriting
            # KV-cache state warmed by earlier cells.
            prefix_ns = f"c{conc}-{policy}" if isolate else ""
            samples = generate_shared_prefix_workload(
                num_requests=args.requests,
                num_tenants=args.tenants,
                system_prompt_tokens=args.system_tokens,
                max_tokens=args.max_tokens,
                model=args.model,
                seed=args.seed,
                zipf_skew=args.zipf_skew,
                prefix_namespace=prefix_ns,
            )
            console.print(
                f"  Running policy=[cyan]{policy}[/cyan] concurrency=[cyan]{conc}[/cyan] "
                f"(warmup={args.warmup})..."
            )
            run_results, summary = await run_concurrency_benchmark(
                args.base_url,
                samples,
                policy=policy,
                concurrency=conc,
                warmup_requests=args.warmup,
                workload="shared-prefix",
                slo_ttft_ms=args.slo_ttft_ms,
                slo_tpot_ms=args.slo_tpot_ms,
                transport=transport,
            )
            all_results.extend(run_results)
            summaries.append(summary)

    artifacts = _persist_artifacts(
        args.output_dir,
        all_results,
        summaries,
        title="InferGrid Policy Comparison Benchmark Report",
    )
    _render_rich_summary(console, summaries)
    console.print(f"Artifacts written to [bold]{args.output_dir}[/bold]:")
    for key, path in artifacts.items():
        console.print(f"  - {key}: {path}")

    if args.assert_prefix_beats_rr and not _check_prefix_beats_rr(summaries, console):
        return 2
    return 0


async def _run_burst(
    args: argparse.Namespace,
    console: Console,
    *,
    transport: httpx.AsyncBaseTransport | None,
) -> int:
    _validate_common_args(args)
    if args.max_concurrency < 1:
        raise ValueError(f"--max-concurrency must be >= 1, got {args.max_concurrency}")
    schedule = generate_burst_schedule(
        baseline_rps=args.baseline_rps,
        burst_rps=args.burst_rps,
        baseline_s=args.baseline_s,
        burst_s=args.burst_s,
        cooldown_s=args.cooldown_s,
        seed=args.seed,
    )
    if not schedule:
        raise ValueError(
            "burst schedule generated 0 arrivals; increase baseline/burst RPS or phase durations"
        )

    samples = generate_shared_prefix_workload(
        num_requests=len(schedule),
        num_tenants=args.tenants,
        system_prompt_tokens=args.system_tokens,
        max_tokens=args.max_tokens,
        model=args.model,
        seed=args.seed,
        zipf_skew=args.zipf_skew,
    )
    console.print(
        f"[bold]InferGrid Burst[/bold] target={args.base_url} policy={args.policy} "
        f"scheduled_requests={len(schedule)} "
        f"({args.baseline_rps}->{args.burst_rps}->{args.baseline_rps} rps)"
    )

    results, summary = await run_scheduled_benchmark(
        args.base_url,
        samples,
        schedule,
        policy=args.policy,
        max_concurrency=args.max_concurrency,
        warmup_requests=args.warmup,
        workload="burst-autoscale",
        slo_ttft_ms=args.slo_ttft_ms,
        slo_tpot_ms=args.slo_tpot_ms,
        transport=transport,
    )
    artifacts = _persist_artifacts(
        args.output_dir,
        results,
        [summary],
        title="InferGrid Burst Autoscaling Benchmark Report",
    )
    _render_rich_summary(console, [summary])
    console.print(f"Artifacts written to [bold]{args.output_dir}[/bold]:")
    for key, path in artifacts.items():
        console.print(f"  - {key}: {path}")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """CLI entrypoint for ``infergrid-bench``; returns process exit status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    console = Console()
    err_console = Console(stderr=True)

    try:
        if args.command == "compare":
            return asyncio.run(_run_compare(args, console, transport=transport))
        if args.command == "burst":
            return asyncio.run(_run_burst(args, console, transport=transport))
        err_console.print(f"[red]Unknown command: {args.command}[/red]")
        return 2
    except ValueError as exc:
        err_console.print(f"[red]Configuration error: {exc}[/red]")
        return 2


if __name__ == "__main__":
    sys.exit(main())
