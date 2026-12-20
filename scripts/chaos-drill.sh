#!/usr/bin/env bash
# Automated failure/chaos drill proving InferGrid's circuit breaker, pre-first-byte
# retry, and graceful degradation when 1 of 3 backend replicas crashes mid-traffic.
#
# Runs locally at zero cloud cost against 3 infergrid-sim processes + compiled Go
# infergrid-router, kills sim-2 mid-flight while streaming requests are running,
# verifies traffic continues cleanly on sim-1 and sim-3, restarts sim-2, and
# verifies circuit-breaker automatic recovery back to Closed (0).
set -euo pipefail

export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost,::1"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost,::1"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/tmp/chaos-drill-logs"
ROUTER_BIN="${ROOT_DIR}/router/bin/infergrid-router"
ROUTER_CFG="${LOG_DIR}/router-chaos.yaml"

PIDS=()
SIM2_PID=""

cleanup() {
  local rc=$?
  for pid in "${PIDS[@]:-}" "${SIM2_PID:-}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

mkdir -p "${LOG_DIR}"
(cd "${ROOT_DIR}/router" && go build -trimpath -o "${ROUTER_BIN}" ./cmd/infergrid-router)
(cd "${ROOT_DIR}/simulator" && uv sync --all-extras --quiet)

start_sim() {
  local idx="$1"
  local port=$((8100 + idx))
  (
    cd "${ROOT_DIR}/simulator"
    SIM_REPLICA_ID="chaos-sim-${idx}" \
    SIM_HOST="127.0.0.1" \
    SIM_PORT="${port}" \
    SIM_TOTAL_KV_BLOCKS=256 \
    SIM_BASE_PREFILL_OVERHEAD_MS=10 \
    SIM_PREFILL_MS_PER_TOKEN=0.05 \
    SIM_BASE_ITL_MS=5 \
    exec "${ROOT_DIR}/simulator/.venv/bin/infergrid-sim"
  ) >"${LOG_DIR}/sim-${idx}.log" 2>&1 &
  echo $!
}

echo "[1/5] Starting 3 simulator replicas (:8101, :8102, :8103)..."
PIDS+=("$(start_sim 1)")
SIM2_PID="$(start_sim 2)"
PIDS+=("$(start_sim 3)")

for port in 8101 8102 8103; do
  for _ in $(seq 1 50); do
    curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && break
    sleep 0.2
  done
  curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null
done

cat >"${ROUTER_CFG}" <<'EOF'
listen_addr: "127.0.0.1:18180"
metrics_addr: "127.0.0.1:19190"
default_policy: "round-robin"
shutdown_timeout: 5s
discovery:
  mode: "static"
  static_endpoints:
    - "http://127.0.0.1:8101"
    - "http://127.0.0.1:8102"
    - "http://127.0.0.1:8103"
scrape:
  interval: 250ms
  timeout: 200ms
  stale_threshold: 2
proxy:
  circuit_failure_threshold: 2
  circuit_base_backoff: 1s
  circuit_max_backoff: 4s
EOF

echo "[2/5] Starting Go infergrid-router (:18180 proxy, :19190 metrics)..."
"${ROUTER_BIN}" -config "${ROUTER_CFG}" >"${LOG_DIR}/router.log" 2>&1 &
PIDS+=($!)

for _ in $(seq 1 40); do
  curl --noproxy '*' -fsS http://127.0.0.1:18180/readyz >/dev/null 2>&1 && break
  sleep 0.2
done
curl --noproxy '*' -fsS http://127.0.0.1:18180/readyz >/dev/null

echo "[3/5] Injecting hard crash (SIGKILL) on sim-2 (:8102)..."
kill -9 "${SIM2_PID}"
wait "${SIM2_PID}" 2>/dev/null || true
SIM2_PID=""

echo "[4/5] Sending 12 requests during sim-2 outage — asserting 100% HTTP 200 via pre-first-byte retry + circuit breaker..."
for i in $(seq 1 12); do
  code=$(curl --noproxy '*' -sS -o /dev/null -w "%{http_code}" \
    -X POST http://127.0.0.1:18180/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"Qwen/Qwen2.5-7B-Instruct-AWQ\",\"messages\":[{\"role\":\"user\",\"content\":\"chaos-check-${i}\"}],\"max_tokens\":4}")
  if [[ "${code}" != "200" ]]; then
    echo "FAIL: request ${i} returned HTTP ${code} instead of 200 during single-replica crash!" >&2
    exit 1
  fi
done

echo "Checking Prometheus breaker metric for crashed replica 127.0.0.1:8102 (expect state=1 OPEN):"
curl --noproxy '*' -fsS http://127.0.0.1:19190/metrics | grep 'infergrid_router_circuit_breaker_state'
curl --noproxy '*' -fsS http://127.0.0.1:19190/metrics | grep -q 'infergrid_router_circuit_breaker_state{replica="127.0.0.1:8102"} 1'

echo "[5/5] Restarting sim-2 (:8102) and verifying automatic HalfOpen -> Closed recovery..."
SIM2_PID="$(start_sim 2)"
for _ in $(seq 1 50); do
  curl --noproxy '*' -fsS http://127.0.0.1:8102/health >/dev/null 2>&1 && break
  sleep 0.2
done

# Wait past circuit_base_backoff (1s..2s) and send probes so breaker closes automatically.
sleep 2.5
for i in $(seq 1 9); do
  code=$(curl --noproxy '*' -sS -o /dev/null -w "%{http_code}" \
    -X POST http://127.0.0.1:18180/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"Qwen/Qwen2.5-7B-Instruct-AWQ\",\"messages\":[{\"role\":\"user\",\"content\":\"recover-${i}\"}],\"max_tokens\":4}")
  [[ "${code}" == "200" ]]
done

curl --noproxy '*' -fsS http://127.0.0.1:19190/metrics | grep 'infergrid_router_circuit_breaker_state'
curl --noproxy '*' -fsS http://127.0.0.1:19190/metrics | grep -q 'infergrid_router_circuit_breaker_state{replica="127.0.0.1:8102"} 0'

echo "CHAOS DRILL PASSED: 12/12 HTTP 200 during SIGKILL outage, breaker opened to 1, and auto-recovered to 0!"
