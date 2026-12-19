"""Integration tests for InferenceEngine and the FastAPI OpenAI-compatible simulator app."""

from __future__ import annotations

import asyncio
import json
import random
import time

import httpx
import pytest
from starlette.requests import ClientDisconnect

from infergrid_sim.app import create_app
from infergrid_sim.config import SimConfig
from infergrid_sim.engine import InferenceEngine, InjectedFaultError


def _make_client(cfg: SimConfig) -> tuple[httpx.AsyncClient, object]:
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://sim.test")
    return client, app


async def test_health_and_models_endpoints() -> None:
    cfg = SimConfig(model_name="Qwen/Qwen2.5-7B-Instruct-AWQ", replica_id="sim-test-0")
    client, _ = _make_client(cfg)
    async with client:
        health = await client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["replica_id"] == "sim-test-0"
        assert body["model"] == "Qwen/Qwen2.5-7B-Instruct-AWQ"

        models = await client.get("/v1/models")
        assert models.status_code == 200
        mbody = models.json()
        assert mbody["object"] == "list"
        assert len(mbody["data"]) == 1
        assert mbody["data"][0]["id"] == "Qwen/Qwen2.5-7B-Instruct-AWQ"


async def test_chat_completions_non_streaming() -> None:
    cfg = SimConfig(
        base_prefill_overhead_ms=1.0,
        prefill_ms_per_token=0.01,
        base_itl_ms=1.0,
    )
    client, _ = _make_client(cfg)
    async with client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [
                    {"role": "system", "content": "You are a concise assistant."},
                    {"role": "user", "content": "Say hello in six tokens."},
                ],
                "max_tokens": 6,
                "stream": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert data["id"].startswith("chatcmpl-")
        assert data["model"] == cfg.model_name
        assert len(data["choices"]) == 1
        choice = data["choices"][0]
        assert choice["index"] == 0
        assert choice["message"]["role"] == "assistant"
        assert choice["message"]["content"] != ""
        assert choice["finish_reason"] == "stop"
        assert data["usage"]["completion_tokens"] == 6
        assert data["usage"]["prompt_tokens"] >= 1
        assert (
            data["usage"]["total_tokens"]
            == data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]
        )


async def test_chat_completions_streaming_sse_contract() -> None:
    cfg = SimConfig(
        base_prefill_overhead_ms=1.0,
        prefill_ms_per_token=0.01,
        base_itl_ms=1.0,
    )
    client, _ = _make_client(cfg)
    async with (
        client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": "Stream five tokens please."}],
                "max_tokens": 5,
                "stream": True,
            },
        ) as resp,
    ):
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        data_lines = [
            line[len("data:") :].strip()
            async for line in resp.aiter_lines()
            if line.startswith("data:")
        ]

    assert data_lines[-1] == "[DONE]"
    chunks = [json.loads(item) for item in data_lines[:-1]]
    # 5 content chunks + 1 final stop chunk
    assert len(chunks) == 6
    content_chunks = chunks[:-1]
    stop_chunk = chunks[-1]

    for chunk in content_chunks:
        assert chunk["object"] == "chat.completion.chunk"
        assert chunk["choices"][0]["delta"]["content"] != ""
        assert chunk["choices"][0]["finish_reason"] is None

    assert stop_chunk["object"] == "chat.completion.chunk"
    assert stop_chunk["choices"][0]["delta"] == {}
    assert stop_chunk["choices"][0]["finish_reason"] == "stop"


async def test_completions_streaming_and_non_streaming() -> None:
    cfg = SimConfig(
        base_prefill_overhead_ms=1.0,
        prefill_ms_per_token=0.01,
        base_itl_ms=1.0,
    )
    client, _ = _make_client(cfg)
    async with client:
        # Non-streaming
        r_json = await client.post(
            "/v1/completions",
            json={
                "model": cfg.model_name,
                "prompt": "PagedAttention partitions KV cache into fixed-size blocks.",
                "max_tokens": 4,
                "stream": False,
            },
        )
        assert r_json.status_code == 200
        body = r_json.json()
        assert body["object"] == "text_completion"
        assert body["choices"][0]["text"] != ""
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"]["completion_tokens"] == 4

        # Streaming
        async with client.stream(
            "POST",
            "/v1/completions",
            json={
                "model": cfg.model_name,
                "prompt": "PagedAttention partitions KV cache into fixed-size blocks.",
                "max_tokens": 3,
                "stream": True,
            },
        ) as r_sse:
            assert r_sse.status_code == 200
            assert r_sse.headers["content-type"].startswith("text/event-stream")
            data_lines = [
                line[len("data:") :].strip()
                async for line in r_sse.aiter_lines()
                if line.startswith("data:")
            ]

    assert data_lines[-1] == "[DONE]"
    chunks = [json.loads(item) for item in data_lines[:-1]]
    assert len(chunks) == 4  # 3 token chunks + 1 stop chunk
    for chunk in chunks[:-1]:
        assert chunk["object"] == "text_completion"
        assert chunk["choices"][0]["text"] != ""
        assert chunk["choices"][0]["finish_reason"] is None
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


async def test_prefix_cache_hit_cuts_prefill_ttft_dramatically() -> None:
    cfg = SimConfig(
        total_kv_blocks=256,
        block_size_bytes=64,
        tokens_per_block=16,
        base_prefill_overhead_ms=5.0,
        prefill_ms_per_token=0.25,  # ~800 tokens -> ~200ms uncached prefill vs ~5ms cached
        base_itl_ms=1.0,
    )
    client, app = _make_client(cfg)
    shared_system = "System instruction context for prefix caching benchmark. " * 60

    async def measure_ttft(user_msg: str) -> float:
        start = time.monotonic()
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [
                    {"role": "system", "content": shared_system},
                    {"role": "user", "content": user_msg},
                ],
                "max_tokens": 2,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            ttft: float | None = None
            async for line in resp.aiter_lines():
                if line.startswith("data:") and ttft is None:
                    payload = line[len("data:") :].strip()
                    if payload and payload != "[DONE]":
                        chunk = json.loads(payload)
                        if chunk["choices"][0]["delta"].get("content"):
                            ttft = time.monotonic() - start
            assert ttft is not None
            return ttft

    async with client:
        cold_ttft = await measure_ttft("Question 1: summarize section A.")
        warm_ttft = await measure_ttft("Question 2: summarize section B.")

    assert cold_ttft >= 0.14
    assert warm_ttft < cold_ttft * 0.4

    engine = app.state.engine  # type: ignore[attr-defined]
    labels = engine.metrics.labels
    queries = engine.metrics.registry.get_sample_value("vllm:prefix_cache_queries_total", labels)
    hits = engine.metrics.registry.get_sample_value("vllm:prefix_cache_hits_total", labels)
    assert queries is not None and queries > 80
    assert hits is not None and hits > 40
    # Second request hit nearly all blocks of the shared system prompt (~45%+ aggregate across 2)
    assert (hits / queries) > 0.45


async def test_metrics_endpoint_exposes_all_vllm_metrics_and_content_type() -> None:
    cfg = SimConfig(
        base_prefill_overhead_ms=1.0,
        prefill_ms_per_token=0.01,
        base_itl_ms=2.0,
    )
    client, app = _make_client(cfg)
    async with client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": "Emit metrics sample."}],
                "max_tokens": 3,
                "stream": False,
            },
        )
        assert resp.status_code == 200

        mresp = await client.get("/metrics")
        assert mresp.status_code == 200
        assert mresp.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
        text = mresp.text

    expected_names = [
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:num_preemptions_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:time_to_first_token_seconds_count",
        "vllm:time_per_output_token_seconds_count",
        "vllm:e2e_request_latency_seconds_count",
    ]
    for name in expected_names:
        assert name in text, f"missing {name} from /metrics output"

    engine = app.state.engine  # type: ignore[attr-defined]
    labels = engine.metrics.labels
    reg = engine.metrics.registry
    assert reg.get_sample_value("vllm:num_requests_running", labels) == pytest.approx(0.0)
    assert reg.get_sample_value("vllm:num_requests_waiting", labels) == pytest.approx(0.0)
    assert reg.get_sample_value("vllm:kv_cache_usage_perc", labels) == pytest.approx(0.0)
    assert reg.get_sample_value("vllm:gpu_cache_usage_perc", labels) == pytest.approx(0.0)
    assert reg.get_sample_value("vllm:time_to_first_token_seconds_count", labels) == pytest.approx(
        1.0
    )
    assert reg.get_sample_value(
        "vllm:time_per_output_token_seconds_count", labels
    ) == pytest.approx(2.0)
    assert reg.get_sample_value("vllm:e2e_request_latency_seconds_count", labels) == pytest.approx(
        1.0
    )


async def test_chaos_inject_error_rate_returns_openai_500() -> None:
    cfg = SimConfig(inject_error_rate=1.0)
    client, app = _make_client(cfg)
    async with client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": "Trigger chaos 500."}],
                "stream": True,
            },
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"]["type"] == "server_error"
        assert body["error"]["message"] != ""

    engine = app.state.engine  # type: ignore[attr-defined]
    assert engine.running_requests == 0
    assert engine.waiting_requests == 0
    assert engine.kv_pool.active_blocks == 0


async def test_chaos_inject_extra_prefill_ms_delays_ttft() -> None:
    fast_cfg = SimConfig(
        base_prefill_overhead_ms=1.0,
        prefill_ms_per_token=0.0,
        base_itl_ms=1.0,
        inject_extra_prefill_ms=0.0,
    )
    slow_cfg = SimConfig(
        base_prefill_overhead_ms=1.0,
        prefill_ms_per_token=0.0,
        base_itl_ms=1.0,
        inject_extra_prefill_ms=150.0,
    )
    payload = {
        "model": fast_cfg.model_name,
        "messages": [{"role": "user", "content": "Measure extra prefill delay."}],
        "max_tokens": 1,
        "stream": False,
    }

    fast_client, _ = _make_client(fast_cfg)
    async with fast_client:
        # Warmup ASGI pipeline before measuring to avoid one-time setup jitter on busy CI.
        assert (await fast_client.post("/v1/chat/completions", json=payload)).status_code == 200
        t0 = time.monotonic()
        assert (await fast_client.post("/v1/chat/completions", json=payload)).status_code == 200
        fast_elapsed = time.monotonic() - t0

    slow_client, _ = _make_client(slow_cfg)
    async with slow_client:
        assert (await slow_client.post("/v1/chat/completions", json=payload)).status_code == 200
        t0 = time.monotonic()
        assert (await slow_client.post("/v1/chat/completions", json=payload)).status_code == 200
        slow_elapsed = time.monotonic() - t0

    assert slow_elapsed - fast_elapsed >= 0.09


async def test_preemption_requeue_succeeds_after_active_request_drains() -> None:
    # 8 total KV blocks: req1 takes 5 prefix + 1 decode = 6 blocks;
    # req2 needs 4 unique prefix + 1 decode = 5 blocks -> 6 + 5 > 8 -> preempted until req1 drains.
    cfg = SimConfig(
        total_kv_blocks=8,
        block_size_bytes=64,
        tokens_per_block=16,
        max_num_seqs=4,
        base_prefill_overhead_ms=80.0,
        prefill_ms_per_token=0.0,
        base_itl_ms=5.0,
        preemption_requeue_delay_ms=15.0,
        preemption_max_wait_ms=2000.0,
    )
    client, app = _make_client(cfg)

    req1 = {
        "model": "m",
        "prompt": "A" * 300,  # ~5 blocks
        "max_tokens": 4,
        "stream": False,
    }
    req2 = {
        "model": "m",
        "prompt": "B" * 240,  # ~4 blocks
        "max_tokens": 4,
        "stream": False,
    }

    async with client:
        task1 = asyncio.create_task(client.post("/v1/completions", json=req1))
        await asyncio.sleep(0.02)  # Ensure req1 holds active KV blocks first
        task2 = asyncio.create_task(client.post("/v1/completions", json=req2))
        r1, r2 = await asyncio.gather(task1, task2)

    assert r1.status_code == 200
    assert r2.status_code == 200

    engine = app.state.engine  # type: ignore[attr-defined]
    labels = engine.metrics.labels
    preemptions = engine.metrics.registry.get_sample_value("vllm:num_preemptions_total", labels)
    assert preemptions is not None and preemptions >= 1.0
    assert engine.running_requests == 0
    assert engine.waiting_requests == 0
    assert engine.kv_pool.active_blocks == 0


async def test_preemption_exhaustion_returns_503_and_preserves_gauges() -> None:
    cfg = SimConfig(
        total_kv_blocks=8,
        inject_kv_pressure_blocks=8,  # 100% pinned -> zero active blocks available
        preemption_requeue_delay_ms=10.0,
        preemption_max_wait_ms=35.0,
    )
    client, app = _make_client(cfg)
    engine = app.state.engine  # type: ignore[attr-defined]
    labels = engine.metrics.labels

    # Pinned pressure should already be reflected in /metrics before any request arrives
    assert engine.metrics.registry.get_sample_value(
        "vllm:kv_cache_usage_perc", labels
    ) == pytest.approx(1.0)

    async with client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": "Cannot fit into saturated pool."}],
                "stream": True,
            },
        )
        assert resp.status_code == 503
        assert resp.json()["error"]["type"] == "service_unavailable"

    preemptions = engine.metrics.registry.get_sample_value("vllm:num_preemptions_total", labels)
    assert preemptions is not None and preemptions >= 1.0
    assert engine.running_requests == 0
    assert engine.waiting_requests == 0


async def test_concurrency_semaphore_and_queue_accounting() -> None:
    cfg = SimConfig(
        total_kv_blocks=128,
        max_num_seqs=2,
        base_prefill_overhead_ms=30.0,
        prefill_ms_per_token=0.0,
        base_itl_ms=10.0,
        batch_contention_factor=0.2,
    )
    client, app = _make_client(cfg)
    engine = app.state.engine  # type: ignore[attr-defined]

    observed_waiting = 0
    observed_running = 0

    async def poll_state() -> None:
        nonlocal observed_waiting, observed_running
        for _ in range(30):
            observed_waiting = max(observed_waiting, engine.waiting_requests)
            observed_running = max(observed_running, engine.running_requests)
            await asyncio.sleep(0.005)

    async with client:
        poller = asyncio.create_task(poll_state())
        tasks = [
            asyncio.create_task(
                client.post(
                    "/v1/completions",
                    json={
                        "model": "m",
                        "prompt": f"Concurrent request payload {i} " * 4,
                        "max_tokens": 3,
                    },
                )
            )
            for i in range(4)
        ]
        responses = await asyncio.gather(*tasks)
        await poller

    assert all(r.status_code == 200 for r in responses)
    assert observed_running == 2
    assert observed_waiting >= 1
    assert engine.running_requests == 0
    assert engine.waiting_requests == 0
    assert engine.kv_pool.active_blocks == 0


async def test_client_disconnect_mid_stream_releases_kv_and_running_gauge() -> None:
    cfg = SimConfig(
        total_kv_blocks=64,
        base_prefill_overhead_ms=5.0,
        prefill_ms_per_token=0.0,
        base_itl_ms=40.0,
    )
    app = create_app(cfg)
    engine = app.state.engine

    body = json.dumps(
        {
            "model": cfg.model_name,
            "messages": [{"role": "user", "content": "Generate a long stream we will abort."}],
            "max_tokens": 20,
            "stream": True,
        }
    ).encode("utf-8")

    # 1. ASGI 2.3 mid-stream http.disconnect after first SSE token chunk
    disconnect_event = asyncio.Event()
    sent_body_chunks = 0
    observed_active_mid_stream = False
    request_delivered = False

    async def receive_23() -> dict[str, object]:
        nonlocal request_delivered
        if not request_delivered:
            request_delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def send_23(message: dict[str, object]) -> None:
        nonlocal sent_body_chunks, observed_active_mid_stream
        if message["type"] == "http.response.body" and message.get("body"):
            sent_body_chunks += 1
            if sent_body_chunks == 1:
                assert engine.running_requests == 1
                assert engine.kv_pool.active_blocks > 0
                observed_active_mid_stream = True
                disconnect_event.set()

    scope_23 = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    await app(scope_23, receive_23, send_23)
    assert observed_active_mid_stream
    assert sent_body_chunks < 20

    labels = engine.metrics.labels
    assert engine.running_requests == 0
    assert engine.waiting_requests == 0
    assert engine.kv_pool.active_blocks == 0
    assert engine.metrics.registry.get_sample_value(
        "vllm:num_requests_running", labels
    ) == pytest.approx(0.0)
    assert engine.metrics.registry.get_sample_value(
        "vllm:kv_cache_usage_perc", labels
    ) == pytest.approx(0.0)

    # 2. ASGI 2.4+ OSError during send() (raises ClientDisconnect before BackgroundTask)
    request_delivered_24 = False
    chunks_24 = 0

    async def receive_24() -> dict[str, object]:
        nonlocal request_delivered_24
        if not request_delivered_24:
            request_delivered_24 = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send_24(message: dict[str, object]) -> None:
        nonlocal chunks_24
        if message["type"] == "http.response.body" and message.get("body"):
            chunks_24 += 1
            if chunks_24 == 1:
                assert engine.running_requests == 1
                assert engine.kv_pool.active_blocks > 0
                raise OSError("broken pipe")

    scope_24 = {**scope_23, "asgi": {"version": "3.0", "spec_version": "2.4"}}
    with pytest.raises(ClientDisconnect):
        await app(scope_24, receive_24, send_24)

    assert engine.running_requests == 0
    assert engine.waiting_requests == 0
    assert engine.kv_pool.active_blocks == 0
    assert engine.metrics.registry.get_sample_value(
        "vllm:kv_cache_usage_perc", labels
    ) == pytest.approx(0.0)


async def test_invalid_payloads_return_400_openai_error() -> None:
    cfg = SimConfig()
    client, _ = _make_client(cfg)
    async with client:
        r1 = await client.post("/v1/chat/completions", json={"model": cfg.model_name})
        assert r1.status_code == 400
        assert r1.json()["error"]["type"] == "invalid_request_error"

        r2 = await client.post(
            "/v1/chat/completions", json={"model": cfg.model_name, "messages": []}
        )
        assert r2.status_code == 400

        r3 = await client.post("/v1/completions", json={"model": cfg.model_name})
        assert r3.status_code == 400
        assert r3.json()["error"]["type"] == "invalid_request_error"


async def test_max_tokens_default_and_upper_clamping() -> None:
    cfg = SimConfig(
        default_max_tokens=5,
        max_output_tokens=8,
        base_prefill_overhead_ms=0.0,
        prefill_ms_per_token=0.0,
        base_itl_ms=0.0,
    )
    client, _ = _make_client(cfg)
    async with client:
        r_default = await client.post(
            "/v1/completions",
            json={"model": cfg.model_name, "prompt": "default max tokens test"},
        )
        assert r_default.status_code == 200
        assert r_default.json()["usage"]["completion_tokens"] == 5

        r_clamped = await client.post(
            "/v1/completions",
            json={"model": cfg.model_name, "prompt": "clamped max tokens test", "max_tokens": 999},
        )
        assert r_clamped.status_code == 200
        assert r_clamped.json()["usage"]["completion_tokens"] == 8


async def test_batch_contention_increases_decode_latency_under_concurrency() -> None:
    cfg = SimConfig(
        total_kv_blocks=256,
        max_num_seqs=8,
        base_prefill_overhead_ms=0.0,
        prefill_ms_per_token=0.0,
        base_itl_ms=15.0,
        batch_contention_factor=0.6,  # 4 concurrent requests -> 1 + 0.6*3 = 2.8x ITL
    )
    client, _ = _make_client(cfg)
    async with client:
        # Warmup call so ASGI startup costs do not skew solo vs. batched comparison.
        warmup = await client.post(
            "/v1/completions",
            json={"model": "m", "prompt": "warmup decode timing", "max_tokens": 2},
        )
        assert warmup.status_code == 200

        t0 = time.monotonic()
        solo = await client.post(
            "/v1/completions",
            json={"model": "m", "prompt": "solo decode timing test", "max_tokens": 6},
        )
        solo_elapsed = time.monotonic() - t0
        assert solo.status_code == 200

        t1 = time.monotonic()
        batch = await asyncio.gather(
            *[
                client.post(
                    "/v1/completions",
                    json={
                        "model": "m",
                        "prompt": f"batched decode timing test {i}",
                        "max_tokens": 6,
                    },
                )
                for i in range(4)
            ]
        )
        batch_elapsed = time.monotonic() - t1
        assert all(r.status_code == 200 for r in batch)

    # Solo takes ~75ms (5 gaps * 15ms); 4 concurrent requests take ~210ms under contention.
    assert batch_elapsed > solo_elapsed * 1.4


async def test_oversized_request_fast_fails_with_400_and_zero_preemptions() -> None:
    cfg = SimConfig(
        total_kv_blocks=8,
        block_size_bytes=64,
        tokens_per_block=16,
        preemption_requeue_delay_ms=40.0,
        preemption_max_wait_ms=15000.0,
    )
    client, app = _make_client(cfg)
    engine = app.state.engine  # type: ignore[attr-defined]
    labels = engine.metrics.labels

    async with client:
        # 1. Oversized prompt blocks (> 8 blocks) on /v1/chat/completions
        t0 = time.monotonic()
        r_chat = await client.post(
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": "X" * 700}],
                "max_tokens": 4,
            },
        )
        elapsed_chat = time.monotonic() - t0
        assert r_chat.status_code == 400
        assert r_chat.json()["error"]["type"] == "invalid_request_error"
        assert elapsed_chat < 0.1

        # 2. Oversized decode blocks (160 tokens / 16 = 10 decode blocks > 8) on /v1/completions
        t1 = time.monotonic()
        r_cmpl = await client.post(
            "/v1/completions",
            json={
                "model": cfg.model_name,
                "prompt": "short prompt",
                "max_tokens": 160,
            },
        )
        elapsed_cmpl = time.monotonic() - t1
        assert r_cmpl.status_code == 400
        assert r_cmpl.json()["error"]["type"] == "invalid_request_error"
        assert elapsed_cmpl < 0.1

    assert engine.metrics.registry.get_sample_value(
        "vllm:num_preemptions_total", labels
    ) == pytest.approx(0.0)
    assert engine.running_requests == 0
    assert engine.waiting_requests == 0
    assert engine.kv_pool.active_blocks == 0


async def test_admit_cancellation_while_queued_on_semaphore_and_in_preemption_backoff() -> None:
    # Part A: cancel while waiting on max_num_seqs semaphore
    sem_cfg = SimConfig(total_kv_blocks=64, max_num_seqs=1)
    sem_engine = InferenceEngine(sem_cfg)

    holder = await sem_engine.admit({"model": "m", "prompt": "hold slot one"}, max_tokens=2)
    assert sem_engine.running_requests == 1

    queued_task = asyncio.create_task(
        sem_engine.admit({"model": "m", "prompt": "queued behind slot one"}, max_tokens=2)
    )
    await asyncio.sleep(0.01)
    assert sem_engine.waiting_requests == 1

    queued_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued_task

    assert sem_engine.waiting_requests == 0
    assert sem_engine.running_requests == 1
    holder.release()
    assert sem_engine.running_requests == 0
    assert sem_engine.waiting_requests == 0

    # Confirm semaphore slot was cleanly returned
    follow_up = await asyncio.wait_for(
        sem_engine.admit({"model": "m", "prompt": "slot works after cancel"}, max_tokens=2),
        timeout=0.5,
    )
    follow_up.release()
    assert sem_engine.running_requests == 0

    # Part B: cancel while sleeping in preemption backoff
    pre_cfg = SimConfig(
        total_kv_blocks=8,
        block_size_bytes=64,
        tokens_per_block=16,
        max_num_seqs=4,
        preemption_requeue_delay_ms=250.0,
        preemption_max_wait_ms=5000.0,
    )
    pre_engine = InferenceEngine(pre_cfg)

    # Occupy 6 of 8 blocks (5 prefix + 1 decode)
    active = await pre_engine.admit({"model": "m", "prompt": "A" * 300}, max_tokens=1)
    assert pre_engine.running_requests == 1

    # Needs 4 prefix + 1 decode = 5 blocks -> hits PreemptionRequired and sleeps in backoff
    backoff_task = asyncio.create_task(
        pre_engine.admit({"model": "m", "prompt": "B" * 240}, max_tokens=1)
    )
    await asyncio.sleep(0.02)
    assert pre_engine.waiting_requests == 1
    assert pre_engine.running_requests == 1

    backoff_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await backoff_task

    assert pre_engine.waiting_requests == 0
    assert pre_engine.running_requests == 1
    active.release()
    assert pre_engine.running_requests == 0
    assert pre_engine.waiting_requests == 0
    assert pre_engine.kv_pool.active_blocks == 0

    # Confirm all 4 semaphore slots are still available simultaneously
    admitted_all = await asyncio.wait_for(
        asyncio.gather(
            *[
                pre_engine.admit({"model": "m", "prompt": f"slot {i}"}, max_tokens=1)
                for i in range(4)
            ]
        ),
        timeout=0.5,
    )
    assert pre_engine.running_requests == 4
    for item in admitted_all:
        item.release()
    assert pre_engine.running_requests == 0


async def test_request_validation_headers_max_completion_tokens_and_seeded_fault_rate() -> None:
    cfg = SimConfig(
        replica_id="sim-validation-7",
        base_prefill_overhead_ms=0.0,
        prefill_ms_per_token=0.0,
        base_itl_ms=0.0,
    )
    client, _ = _make_client(cfg)

    async with client:
        # Malformed JSON and non-object JSON
        r_bad_json = await client.post(
            "/v1/chat/completions",
            content=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        assert r_bad_json.status_code == 400
        assert r_bad_json.json()["error"]["type"] == "invalid_request_error"

        r_non_obj = await client.post(
            "/v1/completions",
            content=b"[1, 2, 3]",
            headers={"Content-Type": "application/json"},
        )
        assert r_non_obj.status_code == 400
        assert r_non_obj.json()["error"]["type"] == "invalid_request_error"

        # Non-dict items in messages
        r_bad_msg = await client.post(
            "/v1/chat/completions",
            json={"model": cfg.model_name, "messages": ["plain-string-not-object"]},
        )
        assert r_bad_msg.status_code == 400

        # Empty string, empty list, non-string item, and empty string item in prompt
        for bad_prompt in ("", [], ["valid", 123], ["valid", ""]):
            r_bad_prompt = await client.post(
                "/v1/completions",
                json={"model": cfg.model_name, "prompt": bad_prompt},
            )
            assert r_bad_prompt.status_code == 400, f"expected 400 for prompt={bad_prompt!r}"

        # Invalid stream type on both endpoints
        r_bad_stream_chat = await client.post(
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": "false",
            },
        )
        assert r_bad_stream_chat.status_code == 400

        r_bad_stream_cmpl = await client.post(
            "/v1/completions",
            json={"model": cfg.model_name, "prompt": "hello", "stream": 1},
        )
        assert r_bad_stream_cmpl.status_code == 400

        # Invalid max_tokens (string and bool)
        for bad_mt in ("ten", True):
            r_bad_mt = await client.post(
                "/v1/chat/completions",
                json={
                    "model": cfg.model_name,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": bad_mt,
                },
            )
            assert r_bad_mt.status_code == 400

        # max_completion_tokens honored + X-InferGrid-Replica header on JSON & SSE
        r_mct = await client.post(
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": "count four tokens"}],
                "max_completion_tokens": 4,
            },
        )
        assert r_mct.status_code == 200
        assert r_mct.headers["x-infergrid-replica"] == "sim-validation-7"
        assert r_mct.json()["usage"]["completion_tokens"] == 4

        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": cfg.model_name,
                "messages": [{"role": "user", "content": "stream header check"}],
                "max_tokens": 2,
                "stream": True,
            },
        ) as r_sse:
            assert r_sse.status_code == 200
            assert r_sse.headers["x-infergrid-replica"] == "sim-validation-7"
            _ = [line async for line in r_sse.aiter_lines()]

        r_cmpl = await client.post(
            "/v1/completions",
            json={"model": cfg.model_name, "prompt": "completion header check", "max_tokens": 2},
        )
        assert r_cmpl.status_code == 200
        assert r_cmpl.headers["x-infergrid-replica"] == "sim-validation-7"

    # Seeded partial chaos error rate (0 < inject_error_rate < 1)
    seeded_engine = InferenceEngine(
        SimConfig(inject_error_rate=0.5),
        rng=random.Random(42),
    )
    faults = 0
    successes = 0
    for idx in range(20):
        try:
            admitted = await seeded_engine.admit(
                {"model": "m", "prompt": f"seeded trial {idx}"},
                max_tokens=1,
            )
            admitted.release()
            successes += 1
        except InjectedFaultError:
            faults += 1
    assert faults > 0 and successes > 0
    assert faults + successes == 20
    assert seeded_engine.running_requests == 0
    assert seeded_engine.waiting_requests == 0

