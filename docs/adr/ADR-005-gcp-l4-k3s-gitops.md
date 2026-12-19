# ADR-005: Ephemeral GCP L4 Provisioning with Terraform, Ansible, K3s, and ArgoCD

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

Once InferGrid's routing algorithms, observability rules, and KEDA autoscaling are verified locally on the vLLM simulator (`ADR-004`), the platform must be validated on real NVIDIA GPUs running real `vllm/vllm-openai` pods and real NVIDIA DCGM hardware telemetry.

That real-GPU environment must satisfy three demanding engineering goals simultaneously:

1. **Full-Stack GPU Infrastructure Literacy:** Real-world AI infrastructure engineering requires owning the full Linux-to-Kubernetes GPU stack — kernel network/memory tuning, headless NVIDIA drivers, NVIDIA Container Toolkit, `containerd` GPU runtime integration, `nvidia-persistenced`, DCGM Exporter, Kubernetes GPU taints/labels, and the NVIDIA Kubernetes Device Plugin.
2. **Strict Ephemeral Cost Discipline:** Full multi-replica GPU validation (provisioning, running real vLLM benchmarks, capturing Grafana/DCGM telemetry, executing a pod-eviction chaos drill, and tearing down cleanly) must stay under $10 in total cloud spend.
3. **Declarative, Reproducible GitOps Delivery:** The cluster must be reproducible from scratch via code (`terraform apply` -> `ansible-playbook` -> ArgoCD sync) and share the exact same `k8s/base/` manifests used in local `kind` verification.

## Decision

Provision an **ephemeral GCP NVIDIA L4 GPU cluster** using **Terraform (`terraform/gcp-gpu-cluster/`)**, configure the OS/GPU/Kubernetes stack idempotently with **Ansible (`ansible/`)**, and deploy workloads declaratively with **Kustomize (`k8s/`) + ArgoCD (`gitops/`)**:

### 1. Ephemeral GCP Compute & Network Topology (`terraform/gcp-gpu-cluster/`)
- **Network Security:** Dedicated VPC, subnet, and firewall rules restricting SSH, K3s API, and Grafana ingress strictly to an explicit `operator_cidr` variable.
- **Control Plane:** 1 CPU VM (`e2-standard-2`, Ubuntu 24.04) hosting K3s server, Prometheus/Grafana, Jaeger, KEDA, ArgoCD, and `infergrid-router`.
- **GPU Workers:** `gpu_worker_count` (default `2`) GPU VMs (`g2-standard-4`, 1× NVIDIA L4 24 GB GDDR6 at 300 GB/s each, 100 GB balanced Persistent Disk for container layers and per-node HuggingFace model cache).
- **Cost Control:** Spot VMs enabled by default (`use_spot = true`, saving ~65% over on-demand pricing), Terraform `local_file` auto-generating `ansible/inventory/gcp.ini`, and clean `terraform destroy` immediately after benchmark capture so total GPU spend stays strictly under $10 across full validation runs.

### 2. Model & vLLM Serving Configuration (`k8s/overlays/gpu-prod/`)
- **Default Model:** `Qwen/Qwen2.5-7B-Instruct-AWQ` served by `vllm/vllm-openai` with `--enable-prefix-caching --enable-chunked-prefill --gpu-memory-utilization 0.90`, `nvidia.com/gpu: 1`, toleration `nvidia.com/gpu=present:NoSchedule`, a per-node `hostPath` HuggingFace cache directory (`/var/lib/infergrid/hf-cache`, created by Ansible), and a 5-minute `startupProbe` budget for weight loading.
- **Why per-node `hostPath` over a shared PVC on K3s:** K3s's built-in `local-path` storage provisioner only supplies node-local `ReadWriteOnce` (RWO) PVCs. Mounting a single RWO PVC across a 2-replica `vllm` Deployment scheduled onto two separate single-GPU worker nodes would deadlock the second replica in `Pending` / `ContainerCreating`. A per-node `hostPath` directory (`/var/lib/infergrid/hf-cache`) eliminates multi-node volume attachment deadlocks while still persisting downloaded weights across pod restarts on each GPU worker.
- **Why 4-bit AWQ on 24 GB GDDR6 L4:** Setting `--gpu-memory-utilization 0.90` on a 24 GB GDDR6 (300 GB/s) NVIDIA L4 caps vLLM's VRAM pool at `~21.6 GB`. Subtracting `~5.5 GB` for `Qwen2.5-7B-Instruct-AWQ` weights and `~1.5–2.0 GB` for CUDA context plus PyTorch/CUDA-graph activation buffers leaves **`~14–14.5 GB` exclusively for PagedAttention KV-cache blocks**. This generous KV pool lets a single L4 sustain high concurrency and multi-tenant prefix caching without requiring multi-GPU tensor parallelism, while keeping the model overrideable via a single Kustomize env patch.

### 3. Idempotent Node & GPU Configuration (`ansible/`)
Four composable roles executed via `ansible/playbooks/site.yml` and verified by `ansible/playbooks/verify-gpu.yml`:
1. **`base_linux`:** Applies sysctl tuning (`net.core.somaxconn=4096`, `net.ipv4.tcp_max_syn_backlog=4096`, `vm.swappiness=1`), disables swap, raises `nofile` descriptor limits, configures NTP, and prepares `/var/lib/infergrid/hf-cache` for per-node model weight caching.
2. **`nvidia_gpu`:** Installs the headless NVIDIA driver, adds the NVIDIA Container Toolkit repository/package, configures the `nvidia` runtime in `containerd`, enables `nvidia-persistenced`, and asserts `nvidia-smi` exits `0`.
3. **`dcgm_exporter`:** Installs and runs NVIDIA DCGM Exporter with GPU telemetry metrics CSV (SM util, framebuffer VRAM, power, temperature, XID errors) and verifies HTTP `:9400/metrics`.
4. **`k3s_cluster`:** Installs K3s server on the CPU node, joins GPU workers with label `accelerator=nvidia-l4` and taint `nvidia.com/gpu=present:NoSchedule` (preventing CPU system pods from landing on GPU nodes), deploys the NVIDIA Kubernetes Device Plugin DaemonSet, and fetches kubeconfig locally.

### 4. Declarative Delivery (`k8s/` + `gitops/`)
- **Kustomize Base + Overlays:** `k8s/overlays/local-kind/` and `k8s/overlays/gpu-prod/` both inherit from `k8s/base/`, guaranteeing structural parity between zero-cost CI and live GPU deployments.
- **ArgoCD App-of-Apps & Sync Waves:** `gitops/root-application.yaml` and `gitops/applicationset.yaml` deploy components with automated prune and self-heal in deterministic order:
  - **Wave `0` (`observability`):** Prometheus, Alertmanager, Grafana, OTel Collector, Jaeger (ensuring monitoring endpoints exist first).
  - **Wave `1` (`keda`):** KEDA operator and CRDs (ensuring `ScaledObject` CRD is registered before inference manifests apply).
  - **Wave `2` (`vllm` + `router`):** Inference workloads, headless Service, RBAC, PDB, and KEDA `ScaledObject`.

## Alternatives Considered

### Alternative 1: Managed GKE Autopilot or GKE Standard with Managed GPU Node Pools
- **Pros:**
  - Managed Kubernetes control plane, automated node upgrades, and pre-packaged GPU driver DaemonSets.
  - Native GCP cluster autoscaler integration for long-lived production fleets.
- **Cons:**
  - **Opaque GPU plumbing:** GKE Autopilot restricts host-level sysctl tuning, custom DCGM exporter configs, and direct inspection of NVIDIA drivers, `containerd` runtimes, and device-plugin integration — hiding the exact bare-metal/node-level fundamentals that GPU infrastructure engineers must diagnose in production.
  - **Higher cost and slower ephemeral lifecycle:** GKE cluster management fees, longer control-plane/node-pool creation times (~10–15 minutes per spin-up), and extra managed load-balancer resources eat into tight ephemeral budgets compared to spinning up 3 Compute Engine VMs with K3s in ~2–3 minutes.

### Alternative 2: Larger Cloud GPUs (A100 80 GB / H100) or Full-Precision FP16 Models
- **Pros:**
  - Higher raw tokens/second and capacity for 70B-parameter models.
- **Cons:**
  - **Cost and quota barriers:** A100/H100 instances are 5–15x more expensive per hour and frequently blocked by zero default regional quota on new cloud accounts.
  - **FP16 VRAM squeeze on L4:** An FP16 7B model consumes `~14–15 GB` for weights plus `~1.5–2.0 GB` of CUDA/activation overhead inside the `~21.6 GB` cap (`--gpu-memory-utilization 0.90`), leaving only `~4.5–6 GB` for KV blocks — less than half of 4-bit AWQ's `~14–14.5 GB` KV-cache headroom for demonstrating multi-tenant prefix caching.

### Alternative 3: Ad-Hoc Shell Provisioning + Raw `kubectl apply`
- **Pros:**
  - Quick for a single throwaway experiment.
- **Cons:**
  - Non-idempotent, prone to configuration drift, fails to reproduce cleanly after `terraform destroy`, and lacks ordered CRD reconciliation (causing `ScaledObject` apply failures when KEDA is not yet ready).

### Alternative 4: Helm Charts Instead of Kustomize
- **Pros:**
  - Widely used for packaging third-party charts with complex templating logic.
- **Cons:**
  - Go-templated YAML is harder to read, diff, and audit for an internal platform with exactly two overlays (`local-kind` and `gpu-prod`). Kustomize keeps every manifest valid plain YAML, works natively in `kubectl` and ArgoCD, and validates directly with `kubeconform`.

## Consequences & Trade-offs

- **Positive:** Delivers a fully reproducible bare-metal-style Kubernetes GPU stack from VPC to ArgoCD sync waves; demonstrates end-to-end Linux, NVIDIA driver, containerd, DCGM, and K3s fluency; runs complete 2-GPU validation sessions well under $10 before `terraform destroy` eliminates ongoing charges.
- **Trade-off (Spot Preemption Risk):** With `use_spot = true`, GCP may preempt a GPU worker with 30 seconds notice. Operators can flip `use_spot = false` for guaranteed stability during long benchmarks — and when Spot preemption does occur, it serves as a live validation of InferGrid's `EndpointSlice` termination filtering, `PodDisruptionBudget`, and graceful SSE draining.
- **Trade-off (Single Control-Plane Node):** Using one `e2-standard-2` K3s server is intentionally non-HA to minimize ephemeral cost. A long-lived production deployment would upgrade to a 3-node HA control plane (or managed control plane paired with self-managed GPU node groups).
- **Trade-off (Driver/Kernel Maintenance):** Managing NVIDIA drivers via Ansible requires pinning tested Ubuntu 24.04 / NVIDIA driver versions and validating with `ansible-lint` and `verify-gpu.yml`.

## Verification Criteria

1. `terraform fmt -check -recursive` and `terraform validate` pass in `terraform/gcp-gpu-cluster/` (automated in GitHub Actions CI).
2. `ansible-playbook --syntax-check` and `ansible-lint` pass across `ansible/playbooks/` and all four roles (`base_linux`, `nvidia_gpu`, `dcgm_exporter`, `k3s_cluster`) in CI.
3. `kubectl kustomize k8s/overlays/local-kind` and `kubectl kustomize k8s/overlays/gpu-prod` plus `gitops/` manifests pass `kubeconform` validation in CI.
4. During live GCP validation, `ansible/playbooks/verify-gpu.yml` confirms `nvidia-smi` exits `0`, DCGM exposes metrics on `:9400/metrics`, K3s reports 2 GPU workers `Ready` with `nvidia.com/gpu: 1` allocatable, `infergrid-bench compare` captures real vLLM + DCGM benchmark artifacts, and `terraform destroy` leaves zero orphaned cloud resources.
