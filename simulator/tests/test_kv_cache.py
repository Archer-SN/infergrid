"""Unit tests for SimConfig, chained FNV-1a prefix hashing, KVCachePool, and SimMetrics."""

from __future__ import annotations

import json
import math

import pytest

from infergrid_sim.config import SimConfig
from infergrid_sim.kv_cache import KVCachePool, PreemptionRequired, extract_and_chunk
from infergrid_sim.metrics import SimMetrics

# ---------------------------------------------------------------------------
# SimConfig tests
# ---------------------------------------------------------------------------


def test_sim_config_defaults() -> None:
    cfg = SimConfig()
    assert cfg.model_name == "Qwen/Qwen2.5-7B-Instruct-AWQ"
    assert cfg.replica_id != ""
    assert cfg.port == 8000
    assert cfg.total_kv_blocks == 256
    assert cfg.block_size_bytes == 64
    assert cfg.max_prefix_bytes == 65536
    assert cfg.tokens_per_block == 16
    assert cfg.max_num_seqs == 16
    assert cfg.base_prefill_overhead_ms == pytest.approx(15.0)
    assert cfg.prefill_ms_per_token == pytest.approx(0.35)
    assert cfg.base_itl_ms == pytest.approx(15.0)
    assert cfg.batch_contention_factor == pytest.approx(0.06)
    assert cfg.preemption_requeue_delay_ms == pytest.approx(40.0)
    assert cfg.inject_error_rate == pytest.approx(0.0)
    assert cfg.inject_extra_prefill_ms == pytest.approx(0.0)
    assert cfg.inject_kv_pressure_blocks == 0


def test_sim_config_from_env() -> None:
    env = {
        "SIM_MODEL_NAME": "meta-llama/Llama-3.1-8B-Instruct",
        "SIM_REPLICA_ID": "vllm-sim-3",
        "SIM_HOST": "127.0.0.1",
        "SIM_PORT": "9001",
        "SIM_TOTAL_KV_BLOCKS": "512",
        "SIM_BLOCK_SIZE_BYTES": "32",
        "SIM_MAX_PREFIX_BYTES": "8192",
        "SIM_TOKENS_PER_BLOCK": "8",
        "SIM_MAX_NUM_SEQS": "24",
        "SIM_BASE_PREFILL_OVERHEAD_MS": "10.5",
        "SIM_PREFILL_MS_PER_TOKEN": "0.2",
        "SIM_BASE_ITL_MS": "12.0",
        "SIM_BATCH_CONTENTION_FACTOR": "0.08",
        "SIM_PREEMPTION_REQUEUE_DELAY_MS": "25.0",
        "SIM_PREEMPTION_MAX_WAIT_MS": "2000.0",
        "SIM_INJECT_ERROR_RATE": "0.25",
        "SIM_INJECT_EXTRA_PREFILL_MS": "50.0",
        "SIM_INJECT_KV_PRESSURE_BLOCKS": "120",
    }
    cfg = SimConfig.from_env(env)
    assert cfg.model_name == "meta-llama/Llama-3.1-8B-Instruct"
    assert cfg.replica_id == "vllm-sim-3"
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 9001
    assert cfg.total_kv_blocks == 512
    assert cfg.block_size_bytes == 32
    assert cfg.max_prefix_bytes == 8192
    assert cfg.tokens_per_block == 8
    assert cfg.max_num_seqs == 24
    assert cfg.base_prefill_overhead_ms == pytest.approx(10.5)
    assert cfg.prefill_ms_per_token == pytest.approx(0.2)
    assert cfg.base_itl_ms == pytest.approx(12.0)
    assert cfg.batch_contention_factor == pytest.approx(0.08)
    assert cfg.preemption_requeue_delay_ms == pytest.approx(25.0)
    assert cfg.preemption_max_wait_ms == pytest.approx(2000.0)
    assert cfg.inject_error_rate == pytest.approx(0.25)
    assert cfg.inject_extra_prefill_ms == pytest.approx(50.0)
    assert cfg.inject_kv_pressure_blocks == 120


@pytest.mark.parametrize(
    "kwargs",
    [
        {"host": ""},
        {"host": "   "},
        {"port": 0},
        {"port": 70000},
        {"total_kv_blocks": 0},
        {"block_size_bytes": 4},
        {"block_size_bytes": 64, "max_prefix_bytes": 32},
        {"tokens_per_block": 0},
        {"max_num_seqs": 0},
        {"base_prefill_overhead_ms": -1.0},
        {"prefill_ms_per_token": math.nan},
        {"base_itl_ms": math.inf},
        {"batch_contention_factor": -0.1},
        {"preemption_requeue_delay_ms": 0.0},
        {"preemption_requeue_delay_ms": -5.0},
        {"inject_error_rate": -0.01},
        {"inject_error_rate": 1.01},
        {"inject_extra_prefill_ms": -10.0},
        {"inject_kv_pressure_blocks": -1},
    ],
)
def test_sim_config_validation_rejects_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SimConfig(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Prefix chunking & Go router parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_body", "expected"),
    [
        # Golden uint64 hashes computed directly by router/internal/prefix.ExtractAndChunk
        (
            '{"model":"Qwen/Qwen2.5-7B-Instruct-AWQ","messages":['
            '{"role":"system","content":"You are a helpful systems engineering assistant '
            'specializing in distributed KV-cache routing."},'
            '{"role":"user","content":"Explain PagedAttention."}]}',
            [14776553691773988494, 15673039565753715108, 15796894321509950228],
        ),
        (
            '{"model":"qwen-7b","messages":[{"role":"system","content":['
            '{"type":"text","text":"Shared long system context across multiple parts for '
            'prefix caching."},'
            '{"type":"image_url","image_url":{"url":"https://example.com/a.png"}},'
            '{"type":"input_text","text":"Second text segment."}]},'
            '{"role":"user","content":"Question?"}]}',
            [14141470871379448727, 16436858912901515635],
        ),
        (
            '{"model":"qwen-7b","prompt":"The quick brown fox jumps over the lazy dog. '
            'The quick brown fox jumps over the lazy dog."}',
            [14458953341206714593, 17956297031952778440],
        ),
        (
            '{"model":"qwen-7b","prompt":["First segment of the completion prompt with '
            'enough bytes to cross a block boundary.","Second segment."]}',
            [10176198104445855396, 6527676133624878003],
        ),
        (
            '{"model":"qwen-7b","prompt":"สวัสดี InferGrid KV-cache routing '
            'สำหรับระบบกระจายงาน GPU และ PagedAttention"}',
            [2398275384785383015, 6095092554869114334, 1242308380905652064],
        ),
        (
            '{"prompt":"12345678"}',
            [1673424554385515565],
        ),
        (
            '{"prompt":"1234567"}',
            [],
        ),
    ],
)
def test_extract_and_chunk_matches_go_router_bit_for_bit(
    raw_body: str, expected: list[int]
) -> None:
    assert extract_and_chunk(raw_body.encode("utf-8"), 64, 65536) == expected
    # Also verify dict input produces the identical hash sequence
    assert extract_and_chunk(json.loads(raw_body), 64, 65536) == expected


def test_extract_and_chunk_causal_chaining_invariants() -> None:
    system_a = "System prompt A: " + ("shared context block " * 8)
    system_b = "System prompt B: " + ("other context block! " * 8)
    user_1 = "First user question about KV cache."
    user_2 = "Second completely different user question."

    req_a1 = {
        "model": "m",
        "messages": [
            {"role": "system", "content": system_a},
            {"role": "user", "content": user_1},
        ],
    }
    req_a2 = {
        "model": "m",
        "messages": [
            {"role": "system", "content": system_a},
            {"role": "user", "content": user_2},
        ],
    }
    req_b1 = {
        "model": "m",
        "messages": [
            {"role": "system", "content": system_b},
            {"role": "user", "content": user_1},
        ],
    }

    blocks_a1 = extract_and_chunk(req_a1, block_size_bytes=64, max_prefix_bytes=65536)
    blocks_a2 = extract_and_chunk(req_a2, block_size_bytes=64, max_prefix_bytes=65536)
    blocks_b1 = extract_and_chunk(req_b1, block_size_bytes=64, max_prefix_bytes=65536)

    assert len(blocks_a1) >= 3
    # Same system prompt -> identical leading blocks
    assert blocks_a1[:2] == blocks_a2[:2]
    assert blocks_a1[-1] != blocks_a2[-1]
    # Different system prompt with identical trailing user message -> zero shared block hashes
    assert set(blocks_a1).isdisjoint(set(blocks_b1))


def test_extract_and_chunk_edge_cases() -> None:
    assert extract_and_chunk(b"", 64, 65536) == []
    assert extract_and_chunk(b"not-json", 64, 65536) == []
    assert extract_and_chunk({}, 64, 65536) == []
    assert extract_and_chunk({"model": "qwen-7b"}, 64, 65536) == []
    assert extract_and_chunk({"model": "qwen-7b", "messages": []}, 64, 65536) == []
    assert extract_and_chunk({"model": "qwen-7b", "prompt": ""}, 64, 65536) == []
    assert extract_and_chunk({"prompt": "a" * 1024}, 64, 128) == extract_and_chunk(
        {"prompt": "a" * 128}, 64, 128
    )
    assert len(extract_and_chunk({"prompt": "a" * 1024}, 64, 128)) == 2


# ---------------------------------------------------------------------------
# KVCachePool physics tests
# ---------------------------------------------------------------------------


def test_kv_pool_prefix_hit_and_active_vs_idle_usage() -> None:
    pool = KVCachePool(total_blocks=16)
    blocks = [101, 102, 103, 104]

    assert pool.match_prefix(blocks) == 0
    assert pool.usage_ratio() == pytest.approx(0.0)

    handle = pool.allocate_active(blocks, extra_decode_blocks=2)
    # 4 prefix blocks + 2 decode blocks = 6 active blocks -> 6/16
    assert pool.active_blocks == 6
    assert pool.idle_cached_blocks == 0
    assert pool.cached_prefix_blocks == 4
    assert pool.usage_ratio() == pytest.approx(6 / 16)

    # While active, another request sees a full 4-block prefix hit
    assert pool.match_prefix(blocks) == 4

    # Releasing frees decode blocks and moves prefix blocks into idle LRU
    pool.release(handle)
    assert pool.active_blocks == 0
    assert pool.idle_cached_blocks == 4
    assert pool.cached_prefix_blocks == 4
    # Idle evictable prefix blocks do NOT count toward active KV usage_ratio
    assert pool.usage_ratio() == pytest.approx(0.0)

    # Repeated prefix matches 100% from idle LRU
    assert pool.match_prefix(blocks) == 4
    # Partial prefix match stops at the first diverging block
    assert pool.match_prefix([101, 102, 999, 104]) == 2

    # Release is idempotent
    pool.release(handle)
    assert pool.active_blocks == 0
    assert pool.idle_cached_blocks == 4


def test_kv_pool_shared_prefix_refcounting() -> None:
    pool = KVCachePool(total_blocks=16)
    shared = [1, 2, 3, 4]

    h1 = pool.allocate_active(shared + [5], extra_decode_blocks=1)
    # 5 prefix + 1 decode = 6 active
    assert pool.active_blocks == 6

    h2 = pool.allocate_active(shared + [6], extra_decode_blocks=2)
    # Shared [1..4] are refcounted once; +1 for block 6 + 2 decode = 9 active total
    assert pool.active_blocks == 9
    assert pool.usage_ratio() == pytest.approx(9 / 16)

    # Releasing h1 moves only block 5 to idle; shared [1..4] remain active for h2
    pool.release(h1)
    assert pool.active_blocks == 7  # [1,2,3,4,6] + 2 decode
    assert pool.idle_cached_blocks == 1  # [5]

    pool.release(h2)
    assert pool.active_blocks == 0
    assert pool.idle_cached_blocks == 6  # [1,2,3,4,5,6]
    assert pool.usage_ratio() == pytest.approx(0.0)


def test_kv_pool_lru_eviction_preserves_ancestors_and_hot_prefixes() -> None:
    pool = KVCachePool(total_blocks=7)

    # Populate prefix A = [1, 2, 3] and release -> 3 idle blocks, 4 free
    h_a = pool.allocate_active([1, 2, 3], extra_decode_blocks=1)
    pool.release(h_a)

    # Populate prefix B = [10, 20, 30] (+1 decode fits in 4 free) and release -> 6 idle, 1 free
    h_b = pool.allocate_active([10, 20, 30], extra_decode_blocks=1)
    pool.release(h_b)
    assert pool.idle_cached_blocks == 6

    # Touch prefix A so B becomes older than A in LRU order
    assert pool.match_prefix([1, 2, 3]) == 3

    # Allocate prefix C = [100, 101] + 1 decode -> needs 3 physical blocks (1 free + 2 evictions).
    # Because leaf-to-root ordering keeps B's root (10) newer than B's suffixes (30, 20),
    # blocks 30 and 20 are evicted first while block 10 and all of A survive!
    h_c = pool.allocate_active([100, 101], extra_decode_blocks=1)
    assert pool.match_prefix([1, 2, 3]) == 3
    assert pool.match_prefix([10, 20, 30]) == 1  # Root 10 survived; suffixes 20, 30 evicted
    pool.release(h_c)


def test_kv_pool_evicts_idle_before_preemption_and_raises_atomically() -> None:
    pool = KVCachePool(total_blocks=8)

    # Fill 6 idle prefix blocks
    h_idle = pool.allocate_active([1, 2, 3, 4, 5, 6], extra_decode_blocks=1)
    pool.release(h_idle)
    assert pool.idle_cached_blocks == 6

    # Allocate 6 active blocks (unique) -> succeeds by evicting idle blocks
    h_active = pool.allocate_active([10, 11, 12, 13, 14], extra_decode_blocks=1)
    assert pool.active_blocks == 6
    assert pool.idle_cached_blocks == 2
    assert pool.usage_ratio() == pytest.approx(6 / 8)

    # Now try allocating 4 more active blocks -> 6 + 4 = 10 > 8 -> PreemptionRequired!
    # Crucially, failed allocation must NOT evict remaining idle blocks or mutate state.
    with pytest.raises(PreemptionRequired):
        pool.allocate_active([20, 21, 22], extra_decode_blocks=1)

    assert pool.active_blocks == 6
    assert pool.idle_cached_blocks == 2

    # Smaller request (2 blocks) still fits by evicting the 2 remaining idle blocks
    h_small = pool.allocate_active([30], extra_decode_blocks=1)
    assert pool.active_blocks == 8
    assert pool.idle_cached_blocks == 0
    assert pool.usage_ratio() == pytest.approx(1.0)

    pool.release(h_active)
    pool.release(h_small)
    assert pool.active_blocks == 0


def test_kv_pool_pinned_blocks_simulate_kv_pressure() -> None:
    pool = KVCachePool(total_blocks=10, pinned_blocks=8)
    assert pool.usage_ratio() == pytest.approx(0.8)

    # 2 blocks remain available
    h = pool.allocate_active([1], extra_decode_blocks=1)
    assert pool.usage_ratio() == pytest.approx(1.0)

    with pytest.raises(PreemptionRequired):
        pool.allocate_active([2], extra_decode_blocks=1)

    pool.release(h)
    assert pool.usage_ratio() == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# SimMetrics Prometheus exposition tests
# ---------------------------------------------------------------------------


def test_sim_metrics_isolated_registry_and_exact_vllm_names() -> None:
    m1 = SimMetrics(model_name="Qwen/Qwen2.5-7B-Instruct-AWQ")
    m2 = SimMetrics(model_name="other-model")
    assert m1.registry is not m2.registry

    m1.set_kv_cache_usage(0.75)
    m1.set_requests_running(4)
    m1.set_requests_waiting(2)
    m1.inc_preemptions(1)
    m1.record_prefix_cache_query(total_blocks=10, matched_blocks=8)
    m1.observe_ttft(0.042)
    m1.observe_tpot(0.018)
    m1.observe_e2e(0.620)

    exposition = m1.render_latest().decode("utf-8")

    required_metrics = [
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:num_preemptions_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:time_to_first_token_seconds_bucket",
        "vllm:time_per_output_token_seconds_bucket",
        "vllm:e2e_request_latency_seconds_bucket",
    ]
    for metric_name in required_metrics:
        assert metric_name in exposition, f"missing {metric_name} in exposition"

    labels = {"model_name": "Qwen/Qwen2.5-7B-Instruct-AWQ", "engine": "0"}
    assert m1.registry.get_sample_value("vllm:kv_cache_usage_perc", labels) == pytest.approx(0.75)
    assert m1.registry.get_sample_value("vllm:gpu_cache_usage_perc", labels) == pytest.approx(0.75)
    assert m1.registry.get_sample_value("vllm:num_requests_running", labels) == pytest.approx(4.0)
    assert m1.registry.get_sample_value("vllm:num_requests_waiting", labels) == pytest.approx(2.0)
    assert m1.registry.get_sample_value("vllm:num_preemptions_total", labels) == pytest.approx(1.0)
    assert m1.registry.get_sample_value(
        "vllm:prefix_cache_queries_total", labels
    ) == pytest.approx(10.0)
    assert m1.registry.get_sample_value(
        "vllm:prefix_cache_hits_total", labels
    ) == pytest.approx(8.0)

    # Confirm clamping of kv_cache_usage_perc to [0.0, 1.0]
    m1.set_kv_cache_usage(1.5)
    assert m1.registry.get_sample_value("vllm:kv_cache_usage_perc", labels) == pytest.approx(1.0)
    m1.set_kv_cache_usage(-0.2)
    assert m1.registry.get_sample_value("vllm:kv_cache_usage_perc", labels) == pytest.approx(0.0)
