"""Unit tests for infergrid_bench.workloads deterministic generators and arrival schedules."""

from __future__ import annotations

from collections import Counter

import pytest

from infergrid_bench.workloads import (
    PromptSample,
    WorkloadSpec,
    delays_to_arrival_times,
    expected_prefix_sharing_ratio,
    generate_burst_schedule,
    generate_poisson_delays,
    generate_shared_prefix_workload,
)


def test_shared_prefix_workload_determinism() -> None:
    samples_a = generate_shared_prefix_workload(
        num_requests=64,
        num_tenants=8,
        system_prompt_tokens=512,
        max_tokens=32,
        model="qwen2.5-7b-sim",
        seed=42,
    )
    samples_b = generate_shared_prefix_workload(
        num_requests=64,
        num_tenants=8,
        system_prompt_tokens=512,
        max_tokens=32,
        model="qwen2.5-7b-sim",
        seed=42,
    )
    samples_other = generate_shared_prefix_workload(
        num_requests=64,
        num_tenants=8,
        system_prompt_tokens=512,
        max_tokens=32,
        model="qwen2.5-7b-sim",
        seed=99,
    )

    assert samples_a == samples_b
    assert samples_a != samples_other
    assert len(samples_a) == 64
    assert all(isinstance(s, PromptSample) for s in samples_a)

    # All request IDs and user questions must be unique across the workload.
    request_ids = [s.request_id for s in samples_a]
    assert len(set(request_ids)) == 64
    user_queries = [s.messages[1]["content"] for s in samples_a]
    assert len(set(user_queries)) == 64

    # Check tenant prompts: exact byte sizing (~system_prompt_tokens * 4) and distinct per tenant.
    target_bytes = 512 * 4
    prompts_by_tenant: dict[str, set[str]] = {}
    for s in samples_a:
        assert s.model == "qwen2.5-7b-sim"
        assert s.max_tokens == 32
        assert len(s.messages) == 2
        assert s.messages[0]["role"] == "system"
        assert s.messages[1]["role"] == "user"
        sys_prompt = s.messages[0]["content"]
        prompts_by_tenant.setdefault(s.tenant_id, set()).add(sys_prompt)
        byte_len = len(sys_prompt.encode("utf-8"))
        assert abs(byte_len - target_bytes) <= 16

    # Each tenant must map to exactly one deterministic system prompt, and all tenants differ.
    assert len(prompts_by_tenant) <= 8
    unique_prompts = [next(iter(ps)) for ps in prompts_by_tenant.values()]
    assert all(len(ps) == 1 for ps in prompts_by_tenant.values())
    assert len(set(unique_prompts)) == len(unique_prompts)

    # WorkloadSpec helper generates identical samples and exposes expected prefix sharing ratio.
    spec = WorkloadSpec(
        num_requests=64,
        num_tenants=8,
        system_prompt_tokens=512,
        max_tokens=32,
        model="qwen2.5-7b-sim",
        seed=42,
    )
    assert spec.generate() == samples_a
    assert 0.7 < spec.expected_prefix_sharing_ratio() < 1.0


def test_tenant_system_prompts_never_collide_on_first_block() -> None:
    # Even for tiny system prompt budgets (64 bytes = 1 router block), every tenant must differ
    # inside the very first 64-byte chunk so chained FNV-1a block hashes never collide.
    samples = generate_shared_prefix_workload(
        num_requests=200,
        num_tenants=12,
        system_prompt_tokens=16,
        max_tokens=16,
        model="qwen2.5-7b-sim",
        seed=7,
    )
    tenant_first_blocks = {
        s.tenant_id: s.messages[0]["content"].encode("utf-8")[:64] for s in samples
    }
    assert len(tenant_first_blocks) == 12
    assert len(set(tenant_first_blocks.values())) == 12


def test_prefix_namespace_isolates_cells_while_preserving_tenant_sequence() -> None:
    rr_samples = generate_shared_prefix_workload(
        num_requests=32,
        num_tenants=6,
        system_prompt_tokens=64,
        max_tokens=16,
        model="qwen2.5-7b-sim",
        seed=42,
        prefix_namespace="c8-round-robin",
    )
    pkv_samples = generate_shared_prefix_workload(
        num_requests=32,
        num_tenants=6,
        system_prompt_tokens=64,
        max_tokens=16,
        model="qwen2.5-7b-sim",
        seed=42,
        prefix_namespace="c8-prefix-kv-aware",
    )
    # Identical paired tenant sequence and user questions across policies (variance reduction).
    assert [s.tenant_id for s in rr_samples] == [s.tenant_id for s in pkv_samples]
    assert [s.messages[1]["content"] for s in rr_samples] == [
        s.messages[1]["content"] for s in pkv_samples
    ]
    # Zero first-64-byte block collision between cells (no cross-policy KV-cache bleed).
    rr_first = {s.messages[0]["content"].encode("utf-8")[:64] for s in rr_samples}
    pkv_first = {s.messages[0]["content"].encode("utf-8")[:64] for s in pkv_samples}
    assert rr_first.isdisjoint(pkv_first)
    # Exact byte length preserved across namespaces.
    assert all(len(s.messages[0]["content"].encode("utf-8")) == 256 for s in rr_samples)
    assert all(len(s.messages[0]["content"].encode("utf-8")) == 256 for s in pkv_samples)


def test_zipf_skew_concentrates_traffic_on_hot_tenants() -> None:
    uniform_samples = generate_shared_prefix_workload(
        num_requests=1000,
        num_tenants=10,
        system_prompt_tokens=128,
        max_tokens=16,
        model="qwen2.5-7b-sim",
        seed=42,
        zipf_skew=0.0,
    )
    zipf_samples = generate_shared_prefix_workload(
        num_requests=1000,
        num_tenants=10,
        system_prompt_tokens=128,
        max_tokens=16,
        model="qwen2.5-7b-sim",
        seed=42,
        zipf_skew=1.2,
    )

    uniform_counts = Counter(s.tenant_id for s in uniform_samples)
    zipf_counts = Counter(s.tenant_id for s in zipf_samples)

    # Under Zipf(1.2), tenant-00 (rank 1) should carry substantially more traffic than uniform ~10%.
    assert zipf_counts["tenant-00"] > 280
    assert zipf_counts["tenant-00"] > uniform_counts["tenant-00"] * 2.0
    # Top 2 tenants should outweigh bottom 2 tenants by a wide margin.
    top_two = zipf_counts["tenant-00"] + zipf_counts["tenant-01"]
    bottom_two = zipf_counts["tenant-08"] + zipf_counts["tenant-09"]
    assert top_two > bottom_two * 4.0

    # Theoretical prefix reuse increases strictly with Zipf concentration.
    ratio_uniform = expected_prefix_sharing_ratio(
        num_requests=20, num_tenants=10, system_prompt_tokens=512, zipf_skew=0.0
    )
    ratio_zipf = expected_prefix_sharing_ratio(
        num_requests=20, num_tenants=10, system_prompt_tokens=512, zipf_skew=1.2
    )
    assert ratio_zipf > ratio_uniform


def test_expected_prefix_sharing_ratio_bounds_and_properties() -> None:
    # Single request cannot reuse any prefix.
    assert expected_prefix_sharing_ratio(1, 4, 1024) == pytest.approx(0.0)

    # Single tenant with many requests approaches S / (S + U).
    ratio_single_tenant = expected_prefix_sharing_ratio(
        num_requests=1000,
        num_tenants=1,
        system_prompt_tokens=1000,
        user_prompt_tokens=25,
    )
    expected_upper = (999 / 1000) * (1000 / 1025)
    assert ratio_single_tenant == pytest.approx(expected_upper, rel=1e-6)

    # Fewer tenants -> higher prefix reuse.
    r_few = expected_prefix_sharing_ratio(50, 4, 1024)
    r_many = expected_prefix_sharing_ratio(50, 20, 1024)
    assert r_few > r_many

    # Longer system prompt -> higher prefix token fraction.
    r_short = expected_prefix_sharing_ratio(50, 8, 64, user_prompt_tokens=32)
    r_long = expected_prefix_sharing_ratio(50, 8, 2048, user_prompt_tokens=32)
    assert r_long > r_short


def test_poisson_interarrival_times() -> None:
    assert generate_poisson_delays(0, rps=5.0, seed=42) == []

    delays_a = generate_poisson_delays(5000, rps=10.0, seed=42)
    delays_b = generate_poisson_delays(5000, rps=10.0, seed=42)
    assert delays_a == delays_b
    assert len(delays_a) == 5000
    assert delays_a[0] == 0.0
    assert all(d >= 0.0 for d in delays_a)

    # Mean inter-arrival time for requests 1..N-1 should closely approximate 1 / rps = 0.1s.
    sample_mean = sum(delays_a[1:]) / (len(delays_a) - 1)
    assert abs(sample_mean - 0.1) < 0.005

    arrivals = delays_to_arrival_times(delays_a)
    assert arrivals[0] == 0.0
    assert len(arrivals) == len(delays_a)
    assert all(arrivals[i] <= arrivals[i + 1] for i in range(len(arrivals) - 1))


def test_burst_schedule_shape() -> None:
    sched_a = generate_burst_schedule(
        baseline_rps=2.0,
        burst_rps=20.0,
        baseline_s=10.0,
        burst_s=15.0,
        cooldown_s=10.0,
        seed=42,
    )
    sched_b = generate_burst_schedule(
        baseline_rps=2.0,
        burst_rps=20.0,
        baseline_s=10.0,
        burst_s=15.0,
        cooldown_s=10.0,
        seed=42,
    )
    assert sched_a == sched_b
    assert len(sched_a) > 0
    assert all(0.0 <= t < 35.0 for t in sched_a)
    assert all(sched_a[i] < sched_a[i + 1] for i in range(len(sched_a) - 1))

    baseline_count = sum(1 for t in sched_a if 0.0 <= t < 10.0)
    burst_count = sum(1 for t in sched_a if 10.0 <= t < 25.0)
    cooldown_count = sum(1 for t in sched_a if 25.0 <= t < 35.0)

    baseline_rate = baseline_count / 10.0
    burst_rate = burst_count / 15.0
    cooldown_rate = cooldown_count / 10.0

    # Burst phase rate should dramatically exceed baseline and cooldown rates.
    assert burst_rate > baseline_rate * 4.0
    assert burst_rate > cooldown_rate * 4.0


def test_workload_validation_rejects_invalid_params() -> None:
    with pytest.raises(ValueError):
        generate_shared_prefix_workload(0, 4, 256, 32, "m", 42)
    with pytest.raises(ValueError):
        generate_shared_prefix_workload(10, 0, 256, 32, "m", 42)
    with pytest.raises(ValueError):
        generate_shared_prefix_workload(10, 4, 0, 32, "m", 42)
    with pytest.raises(ValueError):
        generate_shared_prefix_workload(10, 4, 256, 0, "m", 42)
    with pytest.raises(ValueError):
        generate_shared_prefix_workload(10, 4, 256, 32, "", 42)
    with pytest.raises(ValueError):
        generate_shared_prefix_workload(10, 4, 256, 32, "m", 42, zipf_skew=-0.5)
    with pytest.raises(ValueError):
        generate_poisson_delays(-1, 5.0, 42)
    with pytest.raises(ValueError):
        generate_poisson_delays(10, 0.0, 42)
    with pytest.raises(ValueError):
        generate_burst_schedule(0.0, 10.0, 5.0, 5.0, 5.0, 42)
    with pytest.raises(ValueError):
        generate_burst_schedule(2.0, 10.0, -1.0, 5.0, 5.0, 42)
    with pytest.raises(ValueError):
        generate_burst_schedule(2.0, 10.0, 5.0, 0.0, 5.0, 42)
