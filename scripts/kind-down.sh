#!/usr/bin/env bash
# Tears down the local InferGrid kind cluster cleanly (auto-detecting Podman vs. Docker).
set -euo pipefail

CLUSTER_NAME="${INFERGRID_KIND_CLUSTER:-infergrid}"
if command -v podman >/dev/null 2>&1 && { ! command -v docker >/dev/null 2>&1 || docker --version 2>&1 | grep -qi podman; }; then
  export KIND_EXPERIMENTAL_PROVIDER=podman
fi

kind delete cluster --name "${CLUSTER_NAME}"
