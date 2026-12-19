"""InferGrid async benchmarking, SLO goodput analysis, and Pareto plotting suite."""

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
    "PromptSample",
    "RequestResult",
    "RunSummary",
    "WorkloadSpec",
    "__version__",
    "delays_to_arrival_times",
    "expected_prefix_sharing_ratio",
    "generate_burst_schedule",
    "generate_poisson_delays",
    "generate_shared_prefix_workload",
    "meets_slo",
    "percentile",
    "render_markdown_report",
    "summarize_results",
    "write_raw_jsonl",
    "write_summary_json",
]
