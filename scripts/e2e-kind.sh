#!/usr/bin/env bash
# End-to-end smoke verification against a running InferGrid Kubernetes cluster
# (kind or GCP K3s). Port-forwards router & Prometheus, verifies /readyz and
# scrape targets, and executes a policy comparison sweep asserting prefix-kv-aware
# beats round-robin on p99 TTFT.
set -euo pipefail

export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost,::1"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost,::1"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/results/k8s-e2e}"
PF_PIDS=()

cleanup() {
  local rc=$?
  for pid in "${PF_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

kubectl -n infergrid port-forward svc/infergrid-router 18080:8080 >/dev/null 2>&1 &
PF_PIDS+=($!)
kubectl -n observability port-forward svc/prometheus 19091:9090 >/dev/null 2>&1 &
PF_PIDS+=($!)

for _ in $(seq 1 40); do
  if curl --noproxy '*' -fsS http://127.0.0.1:18080/readyz >/dev/null 2>&1 && \
     curl --noproxy '*' -fsS http://127.0.0.1:19091/-/ready >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

curl --noproxy '*' -fsS http://127.0.0.1:18080/readyz >/dev/null
curl --noproxy '*' -fsS http://127.0.0.1:19091/-/ready >/dev/null

echo "Running K8s E2E benchmark sweep..."
(
  cd "${ROOT_DIR}/benchmark"
  uv sync --all-extras --quiet
  uv run infergrid-bench compare \
    --base-url http://127.0.0.1:18080 \
    --policies round-robin,least-queue,prefix-kv-aware \
    --concurrencies 6,12 \
    --requests 48 \
    --tenants 12 \
    --system-tokens 1024 \
    --max-tokens 24 \
    --slo-ttft-ms 250 \
    --slo-tpot-ms 35 \
    --warmup 8 \
    --output-dir "${OUT_DIR}" \
    --assert-prefix-beats-rr
)

echo "Verifying Prometheus scraped router & vLLM series..."
curl --noproxy '*' -fsS "http://127.0.0.1:19091/api/v1/query?query=count(infergrid_router_requests_total)" | grep -q '"status":"success"'
curl --noproxy '*' -fsS "http://127.0.0.1:19091/api/v1/query?query=count(vllm:num_requests_running)" | grep -q '"status":"success"'
echo "K8s E2E verification PASSED! Artifacts written to ${OUT_DIR}"
