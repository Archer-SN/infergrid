# InferGrid

**Production LLMOps & KV-Cache-Aware LLM Inference Platform on Kubernetes**

InferGrid is an end-to-end AI infrastructure and model-serving platform covering every layer from bare-metal/cloud GPU provisioning to prefix-cache-aware inference routing, Prometheus/Grafana/OpenTelemetry observability, KV-cache-driven KEDA autoscaling, GitOps delivery with ArgoCD, and reproducible latency/throughput benchmarking.

## Architecture Overview

See the full design specification in [`docs/superpowers/specs/2026-12-19-infergrid-design.md`](docs/superpowers/specs/2026-12-19-infergrid-design.md).

### Planned Milestones
1. **Milestone 1 — Core Data Plane & Local E2E:** Go KV-cache & prefix-aware router (`router/`), faithful Python vLLM simulator (`simulator/`), and async benchmarking & Pareto plotting suite (`benchmark/`).
2. **Milestone 2 — Kubernetes, Observability & Autoscaling:** Kustomize `local-kind` and `gpu-prod` overlays (`k8s/`), Prometheus + Alertmanager + Grafana dashboards + OTel/Jaeger (`observability/`), and KEDA KV-cache/queue autoscaling.
3. **Milestone 3 — Infrastructure-as-Code, GitOps & CI:** Terraform GCP L4 GPU cluster (`terraform/`), Ansible GPU node + DCGM + K3s roles (`ansible/`), ArgoCD App-of-Apps (`gitops/`), and GitHub Actions CI (`.github/workflows/`).
4. **Milestone 4 — Real GCP L4 Validation & SRE Runbooks:** Real vLLM + NVIDIA DCGM benchmarks, Grafana screenshots, pod-eviction failure drill, ADRs, and operational runbooks (`docs/`).

## License

MIT — see [LICENSE](LICENSE).
