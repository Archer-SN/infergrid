#!/usr/bin/env bash
# Local 3-replica end-to-end verification and benchmark runner for InferGrid.
#
# Starts 3 faithful vLLM simulator instances on :8001-:8003 behind the compiled Go
# infergrid-router on :8080 (metrics :9090), runs the shared-prefix multi-tenant
# policy sweep (round-robin vs least-queue vs prefix-kv-aware), verifies that
# prefix-kv-aware beats round-robin on p99 TTFT at peak concurrency, and writes
# reproducible JSON/Markdown/PNG artifacts into results/local-sim/.
set -euo pipefail

# Ensure localhost traffic between simulators, Go router, and benchmark client
# never traverses corporate/host HTTP proxies.
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost,::1"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost,::1"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/results/local-sim}"
LOG_DIR="${ROOT_DIR}/tmp/local-bench-logs"
ROUTER_BIN="${ROOT_DIR}/router/bin/infergrid-router"
ROUTER_CFG="${LOG_DIR}/router-local.yaml"

MODEL="${INFERGRID_BENCH_MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
REQUESTS="${INFERGRID_BENCH_REQUESTS:-72}"
TENANTS="${INFERGRID_BENCH_TENANTS:-12}"
SYSTEM_TOKENS="${INFERGRID_BENCH_SYSTEM_TOKENS:-1024}"
MAX_TOKENS="${INFERGRID_BENCH_MAX_TOKENS:-24}"
CONCURRENCIES="${INFERGRID_BENCH_CONCURRENCIES:-6,12,18}"
SLO_TTFT_MS="${INFERGRID_BENCH_SLO_TTFT_MS:-250}"
SLO_TPOT_MS="${INFERGRID_BENCH_SLO_TPOT_MS:-35}"
WARMUP="${INFERGRID_BENCH_WARMUP:-12}"
SEED="${INFERGRID_BENCH_SEED:-42}"

PIDS=()

cleanup() {
  local rc=$?
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

echo "[1/5] Building Go infergrid-router binary..."
(cd "${ROOT_DIR}/router" && go build -trimpath -o "${ROUTER_BIN}" ./cmd/infergrid-router)

echo "[2/5] Ensuring Python simulator and benchmark environments are synced..."
(cd "${ROOT_DIR}/simulator" && uv sync --all-extras --quiet)
(cd "${ROOT_DIR}/benchmark" && uv sync --all-extras --quiet)

echo "[3/5] Starting 3 faithful vLLM simulator replicas (:8001, :8002, :8003)..."
for i in 1 2 3; do
  port=$((8000 + i))
  (
    cd "${ROOT_DIR}/simulator"
    SIM_REPLICA_ID="sim-${i}" \
    SIM_MODEL_NAME="${MODEL}" \
    SIM_HOST="127.0.0.1" \
    SIM_PORT="${port}" \
    SIM_TOTAL_KV_BLOCKS=320 \
    SIM_MAX_NUM_SEQS=12 \
    SIM_BASE_PREFILL_OVERHEAD_MS=18 \
    SIM_PREFILL_MS_PER_TOKEN=0.35 \
    SIM_BASE_ITL_MS=12 \
    SIM_BATCH_CONTENTION_FACTOR=0.05 \
    exec "${ROOT_DIR}/simulator/.venv/bin/infergrid-sim"
  ) >"${LOG_DIR}/sim-${i}.log" 2>&1 &
  PIDS+=($!)
done

for port in 8001 8002 8003; do
  for _ in $(seq 1 60); do
    if curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.2
  done
  curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null
done

cat >"${ROUTER_CFG}" <<'EOF'
listen_addr: "127.0.0.1:18080"
metrics_addr: "127.0.0.1:19090"
default_policy: "prefix-kv-aware"
shutdown_timeout: 10s
discovery:
  mode: "static"
  static_endpoints:
    - "http://127.0.0.1:8001"
    - "http://127.0.0.1:8002"
    - "http://127.0.0.1:8003"
scrape:
  interval: 250ms
  timeout: 200ms
  stale_threshold: 3
prefix:
  block_size_bytes: 64
  max_prefix_bytes: 65536
  max_blocks_per_replica: 320
  eviction_pressure_threshold: 0.85
scoring:
  prefix_weight: 1.0
  kv_weight: 0.65
  queue_weight: 0.50
  queue_norm: 12.0
  kv_saturation_threshold: 0.90
  saturation_penalty: 2.0
  stale_penalty: 0.75
EOF

echo "[4/5] Starting Go infergrid-router (:18080 proxy, :19090 metrics)..."
"${ROUTER_BIN}" -config "${ROUTER_CFG}" >"${LOG_DIR}/router.log" 2>&1 &
PIDS+=($!)

for _ in $(seq 1 50); do
  if curl --noproxy '*' -fsS "http://127.0.0.1:18080/readyz" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done
curl --noproxy '*' -fsS "http://127.0.0.1:18080/readyz" >/dev/null

echo "[5/5] Running multi-policy shared-prefix benchmark sweep..."
(
  cd "${ROOT_DIR}/benchmark"
  uv run infergrid-bench compare \
    --base-url "http://127.0.0.1:18080" \
    --policies "round-robin,least-queue,prefix-kv-aware" \
    --concurrencies "${CONCURRENCIES}" \
    --model "${MODEL}" \
    --requests "${REQUESTS}" \
    --tenants "${TENANTS}" \
    --system-tokens "${SYSTEM_TOKENS}" \
    --max-tokens "${MAX_TOKENS}" \
    --slo-ttft-ms "${SLO_TTFT_MS}" \
    --slo-tpot-ms "${SLO_TPOT_MS}" \
    --warmup "${WARMUP}" \
    --seed "${SEED}" \
    --output-dir "${OUT_DIR}" \
    --assert-prefix-beats-rr
)

echo ""
echo "Checking router Prometheus metrics endpoint..."
curl --noproxy '*' -fsS "http://127.0.0.1:19090/metrics" | grep -E "^infergrid_router_(requests_total|ttft_seconds_count)" | head -n 12
echo ""
echo "Local E2E benchmark complete! Artifacts saved to: ${OUT_DIR}"
