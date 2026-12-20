#!/usr/bin/env bash
# Bootstraps a local kind Kubernetes cluster with InferGrid (observability + KEDA +
# local-kind simulator overlay + Go KV-aware router). Auto-detects Podman vs. Docker.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLUSTER_NAME="${INFERGRID_KIND_CLUSTER:-infergrid}"

detect_container_engine() {
  if command -v docker >/dev/null 2>&1 && ! docker --version 2>&1 | grep -qi podman; then
    echo "docker"
  elif command -v podman >/dev/null 2>&1; then
    echo "podman"
  elif command -v docker >/dev/null 2>&1; then
    echo "podman"
  else
    echo "ERROR: neither docker nor podman found in PATH" >&2
    exit 1
  fi
}

ENGINE="$(detect_container_engine)"
if [[ "${ENGINE}" == "podman" ]]; then
  export KIND_EXPERIMENTAL_PROVIDER=podman
fi
echo "[1/6] Using container engine: ${ENGINE} (KIND_EXPERIMENTAL_PROVIDER=${KIND_EXPERIMENTAL_PROVIDER:-docker})"

if ! kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
  echo "[2/6] Creating kind cluster '${CLUSTER_NAME}'..."
  kind create cluster --name "${CLUSTER_NAME}" --wait 120s
else
  echo "[2/6] Reusing existing kind cluster '${CLUSTER_NAME}'..."
fi

echo "[3/6] Building local container images (infergrid-router:local, infergrid-simulator:local)..."
"${ENGINE}" build -t infergrid-router:local "${ROOT_DIR}/router"
"${ENGINE}" build -t infergrid-simulator:local "${ROOT_DIR}/simulator"

echo "[4/6] Loading local images into kind cluster '${CLUSTER_NAME}'..."
if [[ "${ENGINE}" == "podman" ]]; then
  mkdir -p "${ROOT_DIR}/tmp"
  "${ENGINE}" save -o "${ROOT_DIR}/tmp/infergrid-router.tar" infergrid-router:local
  "${ENGINE}" save -o "${ROOT_DIR}/tmp/infergrid-simulator.tar" infergrid-simulator:local
  kind load image-archive "${ROOT_DIR}/tmp/infergrid-router.tar" --name "${CLUSTER_NAME}"
  kind load image-archive "${ROOT_DIR}/tmp/infergrid-simulator.tar" --name "${CLUSTER_NAME}"
  rm -f "${ROOT_DIR}/tmp/infergrid-router.tar" "${ROOT_DIR}/tmp/infergrid-simulator.tar"
else
  kind load docker-image infergrid-router:local infergrid-simulator:local --name "${CLUSTER_NAME}"
fi

echo "[5/6] Installing KEDA via Helm and applying observability stack..."
helm repo add kedacore https://kedacore.github.io/charts >/dev/null 2>&1 || true
helm repo update kedacore >/dev/null
helm upgrade --install keda kedacore/keda \
  --namespace keda \
  --create-namespace \
  --wait \
  --timeout 180s

kubectl apply -k "${ROOT_DIR}/observability"
kubectl -n observability rollout status deployment/prometheus --timeout=180s
kubectl -n observability rollout status deployment/grafana --timeout=180s
kubectl -n observability rollout status deployment/otel-collector --timeout=180s
kubectl -n observability rollout status deployment/jaeger --timeout=180s

echo "[6/6] Deploying InferGrid local-kind overlay..."
kubectl apply -k "${ROOT_DIR}/k8s/overlays/local-kind"
kubectl -n infergrid rollout status deployment/vllm --timeout=180s
kubectl -n infergrid rollout status deployment/infergrid-router --timeout=180s

cat <<EOF

InferGrid local kind cluster '${CLUSTER_NAME}' is ready!

Port-forward commands:
  kubectl -n infergrid     port-forward svc/infergrid-router 8080:8080   # OpenAI API (http://127.0.0.1:8080)
  kubectl -n observability port-forward svc/grafana 3000:3000            # Grafana (http://127.0.0.1:3000, admin/infergrid)
  kubectl -n observability port-forward svc/prometheus 9091:9090         # Prometheus (http://127.0.0.1:9091)
  kubectl -n observability port-forward svc/jaeger 16686:16686           # Jaeger Traces (http://127.0.0.1:16686)
EOF
