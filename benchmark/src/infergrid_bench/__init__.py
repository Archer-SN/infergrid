"""InferGrid async benchmarking, SLO goodput analysis, and Pareto plotting suite."""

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
    send_streaming_request,
)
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
from infergrid_bench.workloads import (
    PromptSample,
    WorkloadSpec,
    delays_to_arrival_times,
    expected_prefix_sharing_ratio,
    generate_burst_schedule,
    generate_poisson_delays,
    generate_shared_prefix_workload,
)

__version__ = "0.1.0"

__all__ = [
    "HEADER_POLICY",
    "HEADER_PREFIX_MATCH",
    "HEADER_REPLICA",
    "PromptSample",
    "RequestResult",
    "RunSummary",
    "WorkloadSpec",
    "__version__",
    "delays_to_arrival_times",
    "expected_prefix_sharing_ratio",
    "generate_all_plots",
    "generate_burst_schedule",
    "generate_poisson_delays",
    "generate_shared_prefix_workload",
    "meets_slo",
    "percentile",
    "plot_goodput_comparison",
    "plot_pareto_throughput_vs_p99_ttft",
    "plot_ttft_cdf",
    "render_markdown_report",
    "run_concurrency_benchmark",
    "run_scheduled_benchmark",
    "send_streaming_request",
    "summarize_results",
    "write_raw_jsonl",
    "write_summary_json",
]
