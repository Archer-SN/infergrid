"""FastAPI OpenAI-compatible HTTP/SSE server and CLI entrypoint for the vLLM simulator."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.types import Receive, Scope, Send

from infergrid_sim.config import SimConfig
from infergrid_sim.engine import (
    AdmittedRequest,
    ContextLengthExceededError,
    EngineOverloadedError,
    InferenceEngine,
    InjectedFaultError,
)

METRICS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _openai_error(status_code: int, err_type: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": err_type}},
    )


def _validate_messages(messages: Any) -> str | None:
    if not isinstance(messages, list) or len(messages) == 0:
        return "'messages' must be a non-empty list of message objects"
    if not all(isinstance(msg, dict) for msg in messages):
        return "'messages' must be a non-empty list of message objects"
    return None


def _validate_prompt(prompt: Any) -> str | None:
    if isinstance(prompt, str):
        if prompt == "":
            return "'prompt' must not be empty"
        return None
    if isinstance(prompt, list):
        if len(prompt) == 0:
            return "'prompt' list must not be empty"
        if not all(isinstance(item, str) and item != "" for item in prompt):
            return "'prompt' list items must be non-empty strings"
        return None
    return "'prompt' must be a string or non-empty list of non-empty strings"


def _parse_stream(payload: dict[str, Any]) -> tuple[bool, str | None]:
    raw = payload.get("stream", False)
    if raw is None:
        return False, None
    if not isinstance(raw, bool):
        return False, "'stream' must be a boolean"
    return raw, None


def _parse_max_tokens(payload: dict[str, Any]) -> tuple[int | None, str | None]:
    raw = payload.get("max_tokens")
    if raw is None:
        raw = payload.get("max_completion_tokens")
    if raw is None:
        return None, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None, "max_tokens must be an integer"
    return raw, None


async def _read_json_object(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    try:
        raw = await request.json()
    except Exception:
        return None, _openai_error(400, "invalid_request_error", "Request body must be valid JSON")
    if not isinstance(raw, dict):
        return None, _openai_error(
            400, "invalid_request_error", "Request body must be a JSON object"
        )
    return raw, None


def create_app(cfg: SimConfig | None = None) -> FastAPI:
    """Create an isolated FastAPI application wired to a fresh :class:`InferenceEngine`."""
    config = cfg if cfg is not None else SimConfig.from_env()
    engine = InferenceEngine(config)
    started_at = int(time.time())

    app = FastAPI(
        title="InferGrid Faithful vLLM Simulator",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
    )
    app.state.config = config
    app.state.engine = engine

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "replica_id": config.replica_id,
            "model": config.model_name,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": config.model_name,
                    "object": "model",
                    "created": started_at,
                    "owned_by": "vllm-simulator",
                }
            ],
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(
            content=engine.metrics.render_latest(),
            media_type=METRICS_CONTENT_TYPE,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        payload, err_resp = await _read_json_object(request)
        if err_resp is not None or payload is None:
            return err_resp  # type: ignore[return-value]

        msg_err = _validate_messages(payload.get("messages"))
        if msg_err is not None:
            return _openai_error(400, "invalid_request_error", msg_err)

        max_tokens, mt_err = _parse_max_tokens(payload)
        if mt_err is not None:
            return _openai_error(400, "invalid_request_error", mt_err)

        stream, stream_err = _parse_stream(payload)
        if stream_err is not None:
            return _openai_error(400, "invalid_request_error", stream_err)

        model_id = (
            payload["model"]
            if isinstance(payload.get("model"), str) and payload["model"]
            else config.model_name
        )

        try:
            admitted = await engine.admit(payload, max_tokens=max_tokens)
        except ContextLengthExceededError as exc:
            return _openai_error(400, "invalid_request_error", str(exc))
        except InjectedFaultError as exc:
            return _openai_error(500, "server_error", str(exc))
        except EngineOverloadedError as exc:
            return _openai_error(503, "service_unavailable", str(exc))

        try:
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                return _chat_sse_response(
                    engine=engine,
                    admitted=admitted,
                    completion_id=completion_id,
                    created=created,
                    model_id=model_id,
                    replica_id=config.replica_id,
                )

            result = await engine.complete(admitted)
            return JSONResponse(
                content={
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": result.text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                    },
                },
                headers={"X-InferGrid-Replica": config.replica_id},
            )
        except BaseException:
            admitted.release()
            raise

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        payload, err_resp = await _read_json_object(request)
        if err_resp is not None or payload is None:
            return err_resp  # type: ignore[return-value]

        prompt_err = _validate_prompt(payload.get("prompt"))
        if prompt_err is not None:
            return _openai_error(400, "invalid_request_error", prompt_err)

        max_tokens, mt_err = _parse_max_tokens(payload)
        if mt_err is not None:
            return _openai_error(400, "invalid_request_error", mt_err)

        stream, stream_err = _parse_stream(payload)
        if stream_err is not None:
            return _openai_error(400, "invalid_request_error", stream_err)

        model_id = (
            payload["model"]
            if isinstance(payload.get("model"), str) and payload["model"]
            else config.model_name
        )

        try:
            admitted = await engine.admit(payload, max_tokens=max_tokens)
        except ContextLengthExceededError as exc:
            return _openai_error(400, "invalid_request_error", str(exc))
        except InjectedFaultError as exc:
            return _openai_error(500, "server_error", str(exc))
        except EngineOverloadedError as exc:
            return _openai_error(503, "service_unavailable", str(exc))

        try:
            completion_id = f"cmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                return _completion_sse_response(
                    engine=engine,
                    admitted=admitted,
                    completion_id=completion_id,
                    created=created,
                    model_id=model_id,
                    replica_id=config.replica_id,
                )

            result = await engine.complete(admitted)
            return JSONResponse(
                content={
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": result.text,
                            "logprobs": None,
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                    },
                },
                headers={"X-InferGrid-Replica": config.replica_id},
            )
        except BaseException:
            admitted.release()
            raise

    return app


class _GuardedStreamingResponse(StreamingResponse):
    """StreamingResponse that guarantees stream closure and KV release on any disconnect.

    Starlette's default ``StreamingResponse`` does not wrap ``body_iterator`` in
    ``contextlib.aclosing`` and can exit via ``ClientDisconnect`` before
    background tasks run. Closing the iterator and calling ``on_close`` inside
    ``__call__``'s ``finally`` guarantees zero KV-block or running-gauge leaks
    across both ASGI 2.3 (``http.disconnect``) and ASGI 2.4+ (``OSError``).
    """

    def __init__(
        self,
        content: AsyncIterator[str],
        *,
        on_close: Callable[[], None],
        media_type: str,
        headers: dict[str, str],
    ) -> None:
        super().__init__(content, media_type=media_type, headers=headers)
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                aclose = getattr(self.body_iterator, "aclose", None)
                if callable(aclose):
                    await aclose()
            finally:
                self._on_close()


def _chat_sse_response(
    *,
    engine: InferenceEngine,
    admitted: AdmittedRequest,
    completion_id: str,
    created: int,
    model_id: str,
    replica_id: str,
) -> StreamingResponse:
    async def event_stream() -> AsyncIterator[str]:
        try:
            first = True
            async for token in engine.stream_tokens(admitted):
                delta: dict[str, str] = {"content": token}
                if first:
                    delta = {"role": "assistant", "content": token}
                    first = False
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"

            final_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk, separators=(',', ':'))}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            admitted.release()

    return _GuardedStreamingResponse(
        event_stream(),
        on_close=admitted.release,
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-InferGrid-Replica": replica_id,
        },
    )


def _completion_sse_response(
    *,
    engine: InferenceEngine,
    admitted: AdmittedRequest,
    completion_id: str,
    created: int,
    model_id: str,
    replica_id: str,
) -> StreamingResponse:
    async def event_stream() -> AsyncIterator[str]:
        try:
            async for token in engine.stream_tokens(admitted):
                chunk = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": token,
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"

            final_chunk = {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "text": "",
                        "logprobs": None,
                        "finish_reason": "stop",
                    }
                ],
            }
            yield f"data: {json.dumps(final_chunk, separators=(',', ':'))}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            admitted.release()

    return _GuardedStreamingResponse(
        event_stream(),
        on_close=admitted.release,
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-InferGrid-Replica": replica_id,
        },
    )


def main() -> None:
    """CLI entrypoint for ``infergrid-sim``."""
    cfg = SimConfig.from_env()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
