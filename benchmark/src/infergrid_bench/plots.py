"""Headless publication-quality Matplotlib charts for InferGrid benchmark results."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402

from infergrid_bench.stats import (  # noqa: E402
    POLICY_DISPLAY_ORDER,
    RequestResult,
    RunSummary,
    percentile,
)

_POLICY_STYLES: dict[str, dict[str, str]] = {
    "round-robin": {"color": "#d55e00", "marker": "o", "linestyle": "-"},
    "least-queue": {"color": "#0072b2", "marker": "s", "linestyle": "--"},
    "prefix-kv-aware": {"color": "#009e73", "marker": "^", "linestyle": "-"},
}
_FALLBACK_COLORS: tuple[str, ...] = ("#cc79a7", "#e69f00", "#56b4e9", "#374151")
_FALLBACK_MARKERS: tuple[str, ...] = ("D", "v", "P", "X")

_SLO_COLOR = "#b91c1c"
_DPI = 150

_RC_STYLE: dict[str, object] = {
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#1e293b",
    "axes.titlecolor": "#0f172a",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
    "legend.fontsize": 9.5,
}


def _policy_sort_key(policy: str) -> tuple[int, str]:
    return (POLICY_DISPLAY_ORDER.get(policy, 99), policy)


def _style_for(policy: str, idx: int) -> dict[str, str]:
    if policy in _POLICY_STYLES:
        return _POLICY_STYLES[policy]
    return {
        "color": _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)],
        "marker": _FALLBACK_MARKERS[idx % len(_FALLBACK_MARKERS)],
        "linestyle": "-",
    }


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_pareto_throughput_vs_p99_ttft(
    summaries: Sequence[RunSummary],
    output_path: Path,
) -> Path:
    """Plot Output Throughput (tok/s) vs p99 TTFT (ms) Pareto frontier per routing policy."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(_RC_STYLE):
        fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=_DPI)
        try:
            _clean_spines(ax)
            by_policy: dict[str, list[RunSummary]] = {}
            for s in summaries:
                if s.ttft_p99_ms is not None:
                    by_policy.setdefault(s.policy, []).append(s)

            slo_ttft_ms = summaries[0].slo_ttft_ms if summaries else None
            plotted_any = False
            max_y = 0.0

            for idx, policy in enumerate(sorted(by_policy, key=_policy_sort_key)):
                pts = sorted(by_policy[policy], key=lambda s: s.concurrency)
                xs = [p.output_tokens_per_sec for p in pts]
                ys = [float(p.ttft_p99_ms) for p in pts if p.ttft_p99_ms is not None]
                if not xs or not ys:
                    continue
                plotted_any = True
                max_y = max(max_y, max(ys))
                style = _style_for(policy, idx)
                ax.plot(
                    xs,
                    ys,
                    label=policy,
                    color=style["color"],
                    marker=style["marker"],
                    linestyle=style["linestyle"],
                    linewidth=2.2,
                    markersize=7.5,
                    zorder=3,
                )
                for p in pts:
                    if p.ttft_p99_ms is None:
                        continue
                    ax.annotate(
                        f"c={p.concurrency}",
                        (p.output_tokens_per_sec, p.ttft_p99_ms),
                        textcoords="offset points",
                        xytext=(6, 6),
                        fontsize=8.5,
                        color=style["color"],
                        fontweight="medium",
                    )

            if slo_ttft_ms is not None:
                ax.axhline(
                    slo_ttft_ms,
                    color=_SLO_COLOR,
                    linestyle="--",
                    linewidth=1.5,
                    label=f"SLO TTFT ({slo_ttft_ms:.0f} ms)",
                    zorder=2,
                )
                ax.axhspan(0.0, slo_ttft_ms, color="#dcfce7", alpha=0.28, zorder=1)
                max_y = max(max_y, slo_ttft_ms)

            ax.set_title(
                "Throughput vs. Tail Latency Pareto Curve\n"
                "(Lower-right is better: higher output tok/s, lower p99 TTFT)",
                pad=10,
            )
            ax.set_xlabel("Output Throughput (tokens/sec)")
            ax.set_ylabel("p99 Time-To-First-Token (ms)")
            if plotted_any:
                ax.set_ylim(bottom=0.0, top=max_y * 1.18 if max_y > 0 else 100.0)
                ax.legend(loc="best")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No successful latency observations available",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#64748b",
                )

            fig.tight_layout()
            fig.savefig(output_path, dpi=_DPI)
        finally:
            plt.close(fig)
    return output_path


def plot_ttft_cdf(
    results: Sequence[RequestResult],
    output_path: Path,
    *,
    slo_ttft_ms: float | None = None,
    concurrency: int | None = None,
) -> Path:
    """Plot empirical CDF of TTFT (ms) at peak (or specified) concurrency across policies."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(_RC_STYLE):
        fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=_DPI)
        try:
            _clean_spines(ax)
            target_conc = (
                concurrency
                if concurrency is not None
                else (max(r.concurrency for r in results) if results else None)
            )

            by_policy: dict[str, list[float]] = {}
            if target_conc is not None:
                for r in results:
                    if r.ok and r.ttft_ms is not None and r.concurrency == target_conc:
                        by_policy.setdefault(r.policy, []).append(r.ttft_ms)

            plotted_any = False
            for idx, policy in enumerate(sorted(by_policy, key=_policy_sort_key)):
                xs = sorted(by_policy[policy])
                if not xs:
                    continue
                plotted_any = True
                n = len(xs)
                ys = [((i + 1) / n) * 100.0 for i in range(n)]
                p99_val = percentile(xs, 99.0)
                assert p99_val is not None
                style = _style_for(policy, idx)
                ax.plot(
                    xs,
                    ys,
                    label=f"{policy} (p99={p99_val:.0f} ms)",
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker=style["marker"] if n == 1 else None,
                    linewidth=2.2,
                    zorder=3,
                )

            if slo_ttft_ms is not None:
                ax.axvline(
                    slo_ttft_ms,
                    color=_SLO_COLOR,
                    linestyle="--",
                    linewidth=1.6,
                    label=f"SLO TTFT ({slo_ttft_ms:.0f} ms)",
                    zorder=2,
                )

            for q_ref in (50.0, 95.0, 99.0):
                ax.axhline(q_ref, color="#94a3b8", linestyle=":", linewidth=0.8, alpha=0.65)

            conc_label = f"Concurrency = {target_conc}" if target_conc is not None else "All Runs"
            ax.set_title(f"TTFT Empirical CDF Comparison ({conc_label})", pad=10)
            ax.set_xlabel("Time-To-First-Token (ms)")
            ax.set_ylabel("Cumulative Requests (%)")
            ax.set_ylim(0.0, 103.0)
            ax.set_xlim(left=0.0)

            if plotted_any:
                ax.legend(loc="lower right")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No successful TTFT samples recorded",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#64748b",
                )

            fig.tight_layout()
            fig.savefig(output_path, dpi=_DPI)
        finally:
            plt.close(fig)
    return output_path


def plot_goodput_comparison(
    summaries: Sequence[RunSummary],
    output_path: Path,
) -> Path:
    """Plot grouped bar chart of SLO Goodput (%) across concurrency levels per policy."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(_RC_STYLE):
        fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=_DPI)
        try:
            _clean_spines(ax)
            concurrencies = sorted({s.concurrency for s in summaries})
            policies = sorted({s.policy for s in summaries}, key=_policy_sort_key)
            lookup = {(s.concurrency, s.policy): s.slo_goodput_pct for s in summaries}

            if concurrencies and policies:
                num_policies = len(policies)
                group_width = 0.76
                bar_width = group_width / num_policies
                x_centers = list(range(len(concurrencies)))

                for p_idx, policy in enumerate(policies):
                    style = _style_for(policy, p_idx)
                    offset = (p_idx - (num_policies - 1) / 2.0) * bar_width
                    xs = [c_idx + offset for c_idx in x_centers]
                    heights = [lookup.get((conc, policy), 0.0) for conc in concurrencies]
                    bars = ax.bar(
                        xs,
                        heights,
                        width=bar_width * 0.92,
                        label=policy,
                        color=style["color"],
                        edgecolor="#ffffff",
                        linewidth=0.7,
                        zorder=3,
                    )
                    for bar, val in zip(bars, heights, strict=True):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            val + 1.5,
                            f"{val:.1f}%",
                            ha="center",
                            va="bottom",
                            fontsize=8.5,
                            fontweight="semibold",
                            color="#1e293b",
                        )

                ax.set_xticks(x_centers)
                ax.set_xticklabels([f"c={c}" for c in concurrencies])
                ax.set_ylim(0.0, 114.0)
                ax.legend(loc="upper right")
                first = summaries[0]
                ax.set_title(
                    f"SLO Goodput by Concurrency & Policy\n"
                    f"(Target: TTFT <= {first.slo_ttft_ms:.0f} ms AND "
                    f"TPOT <= {first.slo_tpot_ms:.0f} ms)",
                    pad=10,
                )
            else:
                ax.set_title("SLO Goodput by Concurrency & Policy", pad=10)
                ax.set_ylim(0.0, 105.0)
                ax.text(
                    0.5,
                    0.5,
                    "No summary runs available",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#64748b",
                )

            ax.set_xlabel("Concurrency Level")
            ax.set_ylabel("SLO Goodput (%)")

            fig.tight_layout()
            fig.savefig(output_path, dpi=_DPI)
        finally:
            plt.close(fig)
    return output_path


def generate_all_plots(
    summaries: Sequence[RunSummary],
    results: Sequence[RequestResult],
    output_dir: Path,
) -> dict[str, Path]:
    """Generate all three standard InferGrid PNG charts into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slo_ttft_ms = summaries[0].slo_ttft_ms if summaries else None
    pareto_path = plot_pareto_throughput_vs_p99_ttft(
        summaries, output_dir / "pareto_throughput_vs_p99_ttft.png"
    )
    cdf_path = plot_ttft_cdf(
        results,
        output_dir / "ttft_cdf_comparison.png",
        slo_ttft_ms=slo_ttft_ms,
    )
    goodput_path = plot_goodput_comparison(
        summaries, output_dir / "goodput_comparison.png"
    )
    return {
        "pareto": pareto_path,
        "ttft_cdf": cdf_path,
        "goodput": goodput_path,
    }
