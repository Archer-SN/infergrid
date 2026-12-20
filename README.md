# InferGrid

[![InferGrid CI](https://github.com/Archer-SN/infergrid/actions/workflows/ci.yml/badge.svg)](https://github.com/Archer-SN/infergrid/actions/workflows/ci.yml)
[![Go Version](https://img.shields.io/badge/Go-1.24+-00ADD8?logo=go&logoColor=white)](router/go.mod)
[![Python Version](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](benchmark/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Production LLMOps & KV-Cache-Aware LLM Inference Platform on Kubernetes**

InferGrid is an end-to-end AI infrastructure and model-serving platform covering every layer of a modern GPU inference stack — from ephemeral bare-metal/VM GPU provisioning (**Terraform + Ansible + NVIDIA DCGM + K3s**) to a custom **Go control-plane KV-cache & prefix-aware inference router**, **Prometheus + Grafana + OpenTelemetry/Jaeger** observability, **KV-cache/queue-driven KEDA autoscaling**, **ArgoCD GitOps**, reproducible **SLO Goodput & Pareto benchmarking**, and **production SRE runbooks**.

---

## Why InferGrid Exists

Serving open-weight LLMs (e.g., `Qwen2.5-7B-Instruct-AWQ` on vLLM) behind standard Kubernetes `ClusterIP` Services or round-robin L7 load balancers creates three severe production failure modes:

1. **Prefix-Cache Fragmentation ($1/N$ Hit Rate):** Multi-tenant RAG, coding, and agent workloads share long 1k–4k token system prompts. Round-robin sprays identical prefixes across all $N$ GPU replicas, replicating the same KV blocks $N\times$ in VRAM and triggering constant LRU eviction thrashing.
2. **Broken Autoscaling Signals:** Standard CPU/memory Kubernetes HPAs are blind to GPU PagedAttention KV-cache saturation — host CPU stays idle while VRAM hits 95% and vLLM starts preempting active sequences.
3. **Expensive Iteration Loops:** Testing routing algorithms, KEDA triggers, alerts, and circuit breakers directly on cloud GPUs wastes hours and budget.

**InferGrid solves all three:**
- **Go Control-Plane Router (`router/`):** Watches Kubernetes `EndpointSlices` directly (`client-go`), scrapes each vLLM replica's `/metrics` (`vllm:kv_cache_usage_perc` V1 primary + `vllm:gpu_cache_usage_perc` V0 fallback, running/waiting queues), maintains a **fixed-stride 64-byte chained FNV-1a block-prefix trie + dynamic-capacity per-replica LRU**, and scores replicas using prefix overlap minus KV-cache pressure, queue depth, local anti-herding `InFlight` accounting, and a quadratic load-shedding barrier above 90% KV utilization.
- **KEDA KV/Queue Autoscaling (`k8s/base/keda-scaledobject.yaml`):** Scales vLLM replicas on `max(vllm:num_requests_waiting)` and `avg(vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc)` using `metricType: Value` (avoiding KEDA's `AverageValue` division pitfall), HPA 10%-tolerance-calibrated thresholds, and a 180s scale-down stabilization window to protect 30–90s GPU model cold starts.
- **Faithful Zero-Cost vLLM Simulator (`simulator/`):** Mirrors vLLM's OpenAI SSE wire contract, active-vs-idle PagedAttention KV block pool, preemption physics, and exact `vllm:*` Prometheus metrics with bit-for-bit Go prefix-hash parity — letting the full stack run locally on `kind` and in CI before validating on GCP NVIDIA L4 GPUs.

---

## System Architecture

```mermaid
flowchart LR
    Client["Client / Async Benchmark Suite (Python)"] -->|"OpenAI SSE + X-InferGrid-Policy"| Router["InferGrid Router (Go)\nPrefix Trie + Dynamic LRU + Scorer"]

    subgraph K8s["Kubernetes Cluster (local-kind or GCP K3s + NVIDIA L4 GPUs)"]
        K8sAPI["K8s API (EndpointSlices)"] -.->|"SharedInformer Watch"| Router
        Router -->|"Live /metrics scrape (250-500ms)"| V1["vLLM Replica 1\n(or Simulator)"]
        Router -->|"Live /metrics scrape (250-500ms)"| V2["vLLM Replica N\n(or Simulator)"]
        Router -->|"Unbuffered SSE Proxy"| V1
        Router -->|"Unbuffered SSE Proxy"| V2

        V1 --> Prom["Prometheus + Alert Rules"]
        V2 --> Prom
        Router --> Prom
        DCGM["NVIDIA DCGM Exporter\n(:9400/metrics)"] --> Prom
        Prom --> Graf["Grafana\n(2 Provisioned Dashboards)"]
        Prom --> KEDA["KEDA ScaledObject\n(metricType: Value)"]
        KEDA -.->|"Scale vLLM Deployment"| V2

        Router -->|"OTLP gRPC Spans"| OTel["OTel Collector -> Jaeger"]
        Argo["ArgoCD App-of-Apps"] -.->|"Sync Waves 0 -> 1 -> 2"| K8s
    end

    TF["Terraform (GCP L4 VMs)"] -->|"Generates gcp.ini"| Ans["Ansible Roles\n(Linux, NVIDIA, DCGM, K3s)"]
    Ans -.->|"Bootstraps Nodes"| K8s
```

---

## Verified Benchmark Results (3-Replica Live Local E2E)

Captured via `make bench-local` (`scripts/run-local-benchmark.sh`): compiled Go `infergrid-router` routing live HTTP/SSE streams across 3 `infergrid-sim` replicas (`320` KV blocks/replica, `12` multi-tenant 1,024-token shared system prompts, per-cell byte-0 prefix isolation so zero cross-policy cache bleed occurs, SLO targets `TTFT <= 250 ms` AND `TPOT <= 35 ms`, `72/72` 0% errors on every cell):

| Concurrency | Policy | Output tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p95 (ms) | Pred Prefix | SLO Goodput (%) | Goodput (req/s) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | `round-robin` | 243.1 | 397.4 | 406.9 | 14.3 | 0.45 | 43.1% | 4.36 |
| 6 | `least-queue` | 243.7 | 398.0 | 405.1 | 14.4 | 0.43 | 43.1% | 4.37 |
| 6 | **`prefix-kv-aware`** | **302.4** | **43.2** | **403.1** | 14.9 | **0.77** | **77.8%** | **9.80** |
| 18 | `round-robin` | 495.2 | 398.2 | 1309.9 | 15.9 | 0.32 | 40.3% | 8.31 |
| 18 | `least-queue` | 498.1 | 400.1 | 1378.3 | 15.8 | 0.42 | 40.3% | 8.36 |
| 18 | **`prefix-kv-aware`** | **718.2 (+45.1%)** | **46.4 (8.6× faster)** | **845.6 (-35.4%)** | 17.7 | **0.64** | **75.0% (+34.7 pp)** | **22.44 (+170.1%)** |

### Visual Evidence (`results/local-sim/`)

| TTFT Empirical CDF (Concurrency = 18) | SLO Goodput by Concurrency & Policy |
| :---: | :---: |
| ![TTFT CDF Comparison](results/local-sim/ttft_cdf_comparison.png) | ![SLO Goodput Comparison](results/local-sim/goodput_comparison.png) |

![Throughput vs Tail Latency Pareto Curve](results/local-sim/pareto_throughput_vs_p99_ttft.png)

> Full raw artifacts live in [`results/local-sim/`](results/local-sim/report.md) (`report.md`, `summary.json`, `raw.jsonl`, and PNG plots). Notice the textbook bimodal staircase in the TTFT CDF: `prefix-kv-aware` keeps ~75% of requests in the warm-prefix `<60 ms` regime while `round-robin` and `least-queue` suffer ~60% cold-prefill misses and queueing tails beyond `1,300 ms`.

### Chaos & Resilience Verification (`make chaos-drill`)
- Hard-killing (`SIGKILL`) 1 of 3 active replicas mid-traffic yielded **12/12 HTTP 200** responses via pre-first-byte retry + circuit breaker ejection (`infergrid_router_circuit_breaker_state == 1`).
- Restarting the crashed replica triggered automatic `Open -> HalfOpen -> Closed` recovery (`infergrid_router_circuit_breaker_state == 0`) with zero manual intervention.

---

## Comprehensive Documentation Index

Every subsystem and architectural decision is thoroughly documented with design rationale, equations, trade-offs, and operational procedures:

### Architecture & Decision Records
- **[System Architecture & Scoring Derivation](docs/architecture.md)** — Request lifecycle, scoring math, component boundary table, and failure-mode matrix.
- **[ADR-001: Go Router + Python Simulator/Benchmark Split](docs/adr/ADR-001-go-router-python-bench-sim.md)**
- **[ADR-002: Fixed-Stride Prefix Trie + Dynamic-Pressure LRU + Composite KV Scoring](docs/adr/ADR-002-radix-lru-kv-scoring.md)**
- **[ADR-003: KEDA Scaling on KV-Cache & Queue Depth vs. CPU HPA](docs/adr/ADR-003-keda-kv-queue-autoscaling.md)**
- **[ADR-004: Faithful vLLM Simulator for Zero-Cost Deterministic CI](docs/adr/ADR-004-faithful-vllm-simulator.md)**
- **[ADR-005: Ephemeral GCP L4 VMs + Ansible + K3s + ArgoCD GitOps](docs/adr/ADR-005-gcp-l4-k3s-gitops.md)**

### Component Internals Guides
- **[Go Control-Plane Router (`router/`)](docs/components/router.md)** — Package DAG, `EndpointSlice` discovery, chained FNV-1a prefix trie, circuit breaker state machine, unbuffered SSE proxy, config & OTel reference.
- **[Faithful vLLM Simulator (`simulator/`)](docs/components/simulator.md)** — Active-vs-idle PagedAttention block pool, bit-for-bit Go hash parity, preemption physics, `vllm:*` V1/V0 metrics, and chaos hooks.
- **[Async Benchmarking & Pareto Suite (`benchmark/`)](docs/components/benchmark.md)** — TTFT/TPOT/SLO Goodput formulas, per-cell prefix isolation, shared-prefix/Zipf/burst workloads, and chart reading guide.
- **[Observability Stack (`observability/`)](docs/components/observability.md)** — Prometheus 5s scraping, 5 Alertmanager rules, 2 provisioned 10-panel Grafana dashboards (RED + USE/DCGM), and OTel/Jaeger tracing.
- **[Infrastructure & GitOps (`terraform/`, `ansible/`, `gitops/`)](docs/components/infrastructure.md)** — GCP L4 Terraform module, 4 `ansible-lint` production-profile roles, and ArgoCD sync waves.

### Production SRE Runbooks
- **[Runbook 01: GPU Node Onboarding, Health Verification & XID Error Triage](docs/runbooks/01-gpu-node-onboarding.md)**
- **[Runbook 02: KV-Cache Thrashing, Preemptions & CUDA OOM Triage](docs/runbooks/02-kv-cache-thrashing-and-oom.md)**
- **[Runbook 03: Safe Rolling Model Upgrade & Rollback](docs/runbooks/03-rolling-model-upgrade.md)**
- **[Runbook 04: SLO Degradation & Routing Failure Triage](docs/runbooks/04-slo-degradation-triage.md)**

---

## Repository Structure

```text
infergrid/
├── router/             # Go 1.24+: control-plane KV/prefix-aware router (85-100% test coverage w/ -race)
├── simulator/          # Python/FastAPI: faithful vLLM simulator (54 pytest tests, Go hash & metrics parity)
├── benchmark/          # Python/httpx: async SSE load generator, SLO goodput & Pareto plotter (20 tests)
├── k8s/                # Kustomize base + overlays/{local-kind, gpu-prod} + KEDA ScaledObject
├── observability/      # Prometheus scrape & alert rules, 2 provisioned Grafana JSON dashboards, OTel/Jaeger
├── gitops/             # ArgoCD App-of-Apps (Waves 0/1/2) & multi-env ApplicationSet
├── terraform/          # GCP VPC/firewall + ephemeral NVIDIA L4 GPU cluster + auto-generated Ansible inventory
├── ansible/            # 4 production-profile roles (base_linux, nvidia_gpu, dcgm_exporter, k3s_cluster)
├── scripts/            # Local benchmark, chaos drill, Podman/Docker kind bootstrap, K8s E2E smoke check
├── results/            # Captured local benchmark artifacts (JSON, Markdown, Pareto/CDF/Goodput PNGs)
├── docs/               # Architecture guide, 5 ADRs, 5 component deep-dives, 4 SRE runbooks
├── .github/workflows/  # 6-job CI: Go race, Python pytest/ruff, kubeconform, Terraform, ansible-lint, Docker
└── Makefile            # Unified developer workflow targets
```

---

## Quickstart

### 1. Run All Unit Tests, Race Detector & Linters (Zero Cloud Cost)
```bash
make lint
make test
make validate-k8s
```

### 2. Reproduce the 3-Replica Benchmark & Chaos Drill Locally
```bash
make bench-local    # Generates results/local-sim/{report.md, summary.json, *.png}
make chaos-drill    # SIGKILLs 1 of 3 replicas mid-traffic, proves 100% HTTP 200 & breaker auto-recovery
```

### 3. Deploy Full K8s + KEDA + Prometheus + Grafana + Jaeger Locally (`kind`, Docker or Podman)
```bash
make kind-up        # Auto-detects Podman vs. Docker, installs KEDA, observability, and local-kind overlay
make e2e-kind       # Port-forwards router & Prometheus, runs policy sweep & asserts metrics
make kind-down      # Clean teardown
```

### 4. Deploy to Real NVIDIA L4 GPUs on GCP (Terraform + Ansible + ArgoCD)
See the full cost-safe walkthrough in [`docs/components/infrastructure.md`](docs/components/infrastructure.md):
```bash
cd terraform/gcp-gpu-cluster
cp terraform.tfvars.example terraform.tfvars   # Set project_id & operator_cidr
terraform init && terraform apply              # Creates 1x e2-standard-2 + 2x g2-standard-4 (Spot L4) + gcp.ini

cd ../../ansible
ansible-galaxy collection install -r requirements.yml
ansible-playbook -i inventory/gcp.ini playbooks/site.yml
ansible-playbook -i inventory/gcp.ini playbooks/verify-gpu.yml

export KUBECONFIG="$(pwd)/kubeconfig-gcp.yaml"
kubectl apply -k ../observability
kubectl apply -k ../k8s/overlays/gpu-prod      # Or reconcile declaratively via gitops/argocd/root-application.yaml

# Always teardown right after capturing GPU benchmarks to conserve GCP credits:
cd ../terraform/gcp-gpu-cluster && terraform destroy
```

---

## License

MIT — see [LICENSE](LICENSE).
