.PHONY: help test test-go test-py lint validate-k8s build-router bench-local chaos-drill kind-up kind-down e2e-kind build-images clean

CONTAINER_TOOL := $(shell if command -v docker >/dev/null 2>&1; then echo docker; else echo podman; fi)

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

test-go: ## Run Go router unit & race-detector tests with coverage
	cd router && go vet ./... && go test -race -count=1 -cover ./...

test-py: ## Run Python simulator & benchmark test suites
	cd simulator && uv sync --all-extras --quiet && uv run pytest -v
	cd benchmark && uv sync --all-extras --quiet && uv run pytest -v

test: test-go test-py ## Run all Go and Python tests

lint: ## Run Go formatting/vet and Python ruff lint checks
	@test -z "$$(cd router && gofmt -l .)" || (echo "gofmt needed:"; cd router && gofmt -l .; exit 1)
	cd router && go vet ./...
	cd simulator && uv run ruff check src tests
	cd benchmark && uv run ruff check src tests

build-router: ## Build the Go infergrid-router binary locally
	cd router && go build -trimpath -o bin/infergrid-router ./cmd/infergrid-router

bench-local: build-router ## Run 3-replica local simulator + Go router benchmark and capture results
	./scripts/run-local-benchmark.sh

chaos-drill: build-router ## Run local SIGKILL failure drill verifying failover & breaker auto-recovery
	./scripts/chaos-drill.sh

build-images: ## Build local container images for router and simulator
	$(CONTAINER_TOOL) build -t infergrid-router:local router/
	$(CONTAINER_TOOL) build -t infergrid-simulator:local simulator/

validate-k8s: ## Validate all Kustomize overlays (k8s/base, local-kind, gpu-prod, observability)
	kubectl kustomize k8s/base >/dev/null
	kubectl kustomize k8s/overlays/local-kind >/dev/null
	kubectl kustomize k8s/overlays/gpu-prod >/dev/null
	kubectl kustomize observability >/dev/null

kind-up: ## Create local kind cluster with observability, KEDA, and InferGrid local-kind overlay
	./scripts/kind-up.sh

kind-down: ## Delete the local InferGrid kind cluster
	./scripts/kind-down.sh

e2e-kind: ## Run E2E benchmark and Prometheus scrape assertions against running K8s cluster
	./scripts/e2e-kind.sh

clean: ## Remove local build binaries and temporary scratch artifacts
	rm -rf router/bin tmp
