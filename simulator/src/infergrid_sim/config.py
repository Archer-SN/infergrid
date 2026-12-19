"""Typed runtime configuration loaded from SIM_* environment variables."""

from __future__ import annotations

import math
import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass, field


def _default_replica_id() -> str:
    hostname = socket.gethostname().strip()
    return hostname or "sim-0"


def _parse_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"invalid integer for {key}={raw!r}") from exc


def _parse_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"invalid float for {key}={raw!r}") from exc


def _parse_str(env: Mapping[str, str], key: str, default: str) -> str:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Configuration for the faithful vLLM inference simulator.

    All fields can be overridden via ``SIM_*`` environment variables using
    :meth:`from_env`. Invariants are validated in ``__post_init__`` so invalid
    runtime parameters fail fast at startup.
    """

    model_name: str = "Qwen/Qwen2.5-7B-Instruct-AWQ"
    replica_id: str = field(default_factory=_default_replica_id)
    host: str = "0.0.0.0"
    port: int = 8000

    # KV-cache block geometry and concurrency limits
    total_kv_blocks: int = 256
    block_size_bytes: int = 64
    max_prefix_bytes: int = 65536
    tokens_per_block: int = 16
    max_num_seqs: int = 16

    # Mechanistic latency parameters
    base_prefill_overhead_ms: float = 15.0
    prefill_ms_per_token: float = 0.35
    base_itl_ms: float = 15.0
    batch_contention_factor: float = 0.06
    preemption_requeue_delay_ms: float = 40.0
    preemption_max_wait_ms: float = 15000.0

    # Output token bounds
    default_max_tokens: int = 32
    max_output_tokens: int = 512

    # Deterministic chaos hooks (all disabled by default)
    inject_error_rate: float = 0.0
    inject_extra_prefill_ms: float = 0.0
    inject_kv_pressure_blocks: int = 0

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")
        if not self.replica_id.strip():
            raise ValueError("replica_id must not be empty")
        if not self.host.strip():
            raise ValueError("host must be non-empty")
        if not (1 <= self.port <= 65535):
            raise ValueError(f"port must be in [1, 65535], got {self.port}")
        if self.total_kv_blocks < 1:
            raise ValueError(f"total_kv_blocks must be >= 1, got {self.total_kv_blocks}")
        if self.block_size_bytes < 8:
            raise ValueError(f"block_size_bytes must be >= 8, got {self.block_size_bytes}")
        if self.max_prefix_bytes < self.block_size_bytes:
            raise ValueError(
                f"max_prefix_bytes ({self.max_prefix_bytes}) must be >= "
                f"block_size_bytes ({self.block_size_bytes})"
            )
        if self.tokens_per_block < 1:
            raise ValueError(f"tokens_per_block must be >= 1, got {self.tokens_per_block}")
        if self.max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be >= 1, got {self.max_num_seqs}")
        if self.default_max_tokens < 1 or self.max_output_tokens < 1:
            raise ValueError("default_max_tokens and max_output_tokens must be >= 1")
        if self.default_max_tokens > self.max_output_tokens:
            raise ValueError(
                f"default_max_tokens ({self.default_max_tokens}) must be <= "
                f"max_output_tokens ({self.max_output_tokens})"
            )

        non_negative_floats = {
            "base_prefill_overhead_ms": self.base_prefill_overhead_ms,
            "prefill_ms_per_token": self.prefill_ms_per_token,
            "base_itl_ms": self.base_itl_ms,
            "batch_contention_factor": self.batch_contention_factor,
            "preemption_max_wait_ms": self.preemption_max_wait_ms,
            "inject_extra_prefill_ms": self.inject_extra_prefill_ms,
        }
        for name, value in non_negative_floats.items():
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {value}")

        if (
            not math.isfinite(self.preemption_requeue_delay_ms)
            or self.preemption_requeue_delay_ms <= 0.0
        ):
            raise ValueError(
                "preemption_requeue_delay_ms must be finite and > 0, "
                f"got {self.preemption_requeue_delay_ms}"
            )

        if not math.isfinite(self.inject_error_rate) or not (0.0 <= self.inject_error_rate <= 1.0):
            raise ValueError(
                f"inject_error_rate must be finite and in [0.0, 1.0], got {self.inject_error_rate}"
            )
        if self.inject_kv_pressure_blocks < 0:
            raise ValueError(
                f"inject_kv_pressure_blocks must be >= 0, got {self.inject_kv_pressure_blocks}"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SimConfig:
        """Load simulator configuration from ``SIM_*`` environment variables."""
        source = os.environ if env is None else env
        defaults = cls()
        return cls(
            model_name=_parse_str(source, "SIM_MODEL_NAME", defaults.model_name),
            replica_id=_parse_str(source, "SIM_REPLICA_ID", _default_replica_id()),
            host=_parse_str(source, "SIM_HOST", defaults.host),
            port=_parse_int(source, "SIM_PORT", defaults.port),
            total_kv_blocks=_parse_int(source, "SIM_TOTAL_KV_BLOCKS", defaults.total_kv_blocks),
            block_size_bytes=_parse_int(source, "SIM_BLOCK_SIZE_BYTES", defaults.block_size_bytes),
            max_prefix_bytes=_parse_int(source, "SIM_MAX_PREFIX_BYTES", defaults.max_prefix_bytes),
            tokens_per_block=_parse_int(source, "SIM_TOKENS_PER_BLOCK", defaults.tokens_per_block),
            max_num_seqs=_parse_int(source, "SIM_MAX_NUM_SEQS", defaults.max_num_seqs),
            base_prefill_overhead_ms=_parse_float(
                source, "SIM_BASE_PREFILL_OVERHEAD_MS", defaults.base_prefill_overhead_ms
            ),
            prefill_ms_per_token=_parse_float(
                source, "SIM_PREFILL_MS_PER_TOKEN", defaults.prefill_ms_per_token
            ),
            base_itl_ms=_parse_float(source, "SIM_BASE_ITL_MS", defaults.base_itl_ms),
            batch_contention_factor=_parse_float(
                source, "SIM_BATCH_CONTENTION_FACTOR", defaults.batch_contention_factor
            ),
            preemption_requeue_delay_ms=_parse_float(
                source, "SIM_PREEMPTION_REQUEUE_DELAY_MS", defaults.preemption_requeue_delay_ms
            ),
            preemption_max_wait_ms=_parse_float(
                source, "SIM_PREEMPTION_MAX_WAIT_MS", defaults.preemption_max_wait_ms
            ),
            default_max_tokens=_parse_int(
                source, "SIM_DEFAULT_MAX_TOKENS", defaults.default_max_tokens
            ),
            max_output_tokens=_parse_int(
                source, "SIM_MAX_OUTPUT_TOKENS", defaults.max_output_tokens
            ),
            inject_error_rate=_parse_float(
                source, "SIM_INJECT_ERROR_RATE", defaults.inject_error_rate
            ),
            inject_extra_prefill_ms=_parse_float(
                source, "SIM_INJECT_EXTRA_PREFILL_MS", defaults.inject_extra_prefill_ms
            ),
            inject_kv_pressure_blocks=_parse_int(
                source, "SIM_INJECT_KV_PRESSURE_BLOCKS", defaults.inject_kv_pressure_blocks
            ),
        )
