# InferGrid Infrastructure-as-Code & GitOps Guide (`terraform/`, `ansible/`, `gitops/`)

InferGrid separates cloud VM lifecycle (**Terraform**), Linux/GPU/Kubernetes host configuration (**Ansible**), and declarative in-cluster workload delivery (**Kustomize + ArgoCD**). Every layer is version-controlled, idempotent, and validated in CI.

For the architectural trade-offs behind choosing ephemeral Terraform GCE L4 VMs + Ansible + K3s over a click-ops GKE console setup, see [ADR-005](../adr/ADR-005-gcp-l4-k3s-gitops.md).

---

## 1. Provisioning & Delivery Pipeline

```mermaid
flowchart LR
    TF["Terraform\n(terraform/gcp-gpu-cluster)"] -->|"Creates VPC, Firewall,\n1x e2-standard-2 + 2x g2-standard-4 (L4)\n& writes ansible/inventory/gcp.ini"| ANS["Ansible\n(ansible/playbooks/site.yml)"]
    ANS -->|"1. base_linux\n2. nvidia_gpu\n3. dcgm_exporter\n4. k3s_cluster"| K3S["K3s GPU Cluster\n(kubeconfig-gcp.yaml)"]
    K3S -->|"Bootstrap ArgoCD\nor kubectl apply -k"| ARGO["ArgoCD App-of-Apps\n(gitops/argocd/)"]
    ARGO -->|"Wave 0: observability/\nWave 1: KEDA Helm\nWave 2: k8s/overlays/gpu-prod"| WORK["Live vLLM + Go Router\n+ Grafana + Jaeger"]
```

---

## 2. Terraform GCP L4 GPU Cluster (`terraform/gcp-gpu-cluster/`)

### Resources Provisioned
- **Networking:** Dedicated VPC (`infergrid-vpc`), private subnet (`10.42.0.0/20`), full east-west intra-subnet firewall (`allow-internal`), and operator-scoped ingress firewall (`allow-operator`, strictly limited to `var.operator_cidr` on TCP `22` and `6443`).
- **Control Plane (`infergrid-cp-0`):** `e2-standard-2` (2 vCPU, 8 GB RAM, 50 GB balanced PD) running K3s server, Prometheus, Grafana, OTel Collector, Jaeger, and `infergrid-router`. Keeping control-plane and observability pods off the GPU nodes guarantees GPU VRAM and CPU cycles stay dedicated to vLLM.
- **GPU Workers (`infergrid-gpu-0..N`):** Default `2` × `g2-standard-4` VMs (each with **1× NVIDIA L4 24 GB GDDR6**, 4 vCPU, 16 GB RAM, 100 GB balanced PD).
  - `on_host_maintenance = "TERMINATE"` (required by GCE for GPU instances).
  - `use_spot = true` by default — reduces GPU compute cost by ~60–70% so a 3–5 hour multi-replica validation & Grafana capture session uses under $5–$10 of GCP credit.
- **Zero-Copy-Paste Inventory Bridge:** `local_file.ansible_inventory` automatically renders `ansible/inventory/gcp.ini` (gitignored) from `templates/inventory.ini.tftpl`.

### Cost-Safe GCP Workflow
```bash
cd terraform/gcp-gpu-cluster
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your GCP project_id and operator_cidr ("$(curl -s ifconfig.me)/32")

terraform init
terraform plan
terraform apply

# ... run Ansible, deploy gpu-prod, capture benchmarks & Grafana screenshots ...

# ALWAYS destroy immediately afterward to conserve GCP credits:
terraform destroy
```

> **GCP Trial Quota Note:** New GCP Free Trial accounts sometimes default to `NVIDIA_L4_GPUS = 0` quota in a given region until the billing account is upgraded (retaining remaining trial credits) and a quota increase to `2` L4 GPUs in `asia-southeast1` or `us-central1` is approved. Check quotas via `gcloud compute regions describe asia-southeast1 --format="table(quotas.metric,quotas.limit,quotas.usage)"`.

---

## 3. Ansible GPU Node Configuration (`ansible/`)

Four focused, idempotent roles mirror real bare-metal/VM GPU onboarding workflows:

| Role | Target Hosts | Key Responsibilities & Rationale |
| :--- | :--- | :--- |
| `base_linux` | `all` | Installs NTP (`chrony`) & utilities; disables swap permanently (kubelet stability); applies network/memory sysctls (`net.core.somaxconn=4096`, `vm.swappiness=1`, high `inotify` & `nofile=1048576` for SSE streams); creates per-node `/var/lib/infergrid/hf-cache` (`0777`) so multi-node `vllm` pods cache model weights locally without K3s `local-path` RWO PVC deadlocks. |
| `nvidia_gpu` | `gpu_workers` | Installs headless NVIDIA server driver (`nvidia-headless-550-server`) & utilities, reboots once on initial driver load, installs `nvidia-container-toolkit` from NVIDIA's signed APT repo, enables `nvidia-persistenced` (avoids CUDA cold-init latency), and asserts `nvidia-smi -L` detects `GPU 0:`. |
| `dcgm_exporter` | `gpu_workers` | Installs curated `/etc/dcgm-exporter/dcp-metrics-included.csv` matching every DCGM metric queried by InferGrid Grafana dashboards and alerts (`GPU_UTIL`, `MEM_COPY_UTIL`, `FB_USED`, `FB_FREE`, `GPU_TEMP`, `POWER_USAGE`, `XID_ERRORS`), runs NVIDIA DCGM Exporter via systemd on `:9400/metrics`, and verifies HTTP `200`. |
| `k3s_cluster` | `k3s_cluster` | Bootstraps pinned K3s (`v1.31.4+k3s1`) server with public IP TLS SAN, deploys the NVIDIA Kubernetes Device Plugin DaemonSet, joins GPU workers labeled `accelerator=nvidia-l4` and tainted `nvidia.com/gpu=present:NoSchedule`, configures K3s containerd NVIDIA default runtime via `nvidia-ctk`, and fetches `ansible/kubeconfig-gcp.yaml`. |

### Running Ansible Provisioning & GPU Health Verification
```bash
cd ansible
ansible-galaxy collection install -r requirements.yml
ansible-playbook -i inventory/gcp.ini playbooks/site.yml
ansible-playbook -i inventory/gcp.ini playbooks/verify-gpu.yml
export KUBECONFIG="$(pwd)/kubeconfig-gcp.yaml"
kubectl get nodes -L accelerator
```

---

## 4. GitOps Delivery with ArgoCD (`gitops/argocd/`)

InferGrid uses the **App-of-Apps** pattern (`gitops/argocd/root-application.yaml`) plus an optional multi-environment `ApplicationSet` (`gitops/argocd/applicationset.yaml`) with explicit **sync waves** so dependencies become healthy before downstream workloads reconcile:

1. **Sync Wave `0` (`00-observability.yaml`):** Deploys `observability/` (Prometheus + alert rules, Grafana + provisioned dashboards, OTel Collector, Jaeger).
2. **Sync Wave `1` (`01-keda.yaml`):** Deploys KEDA (`kedacore/keda` Helm chart) so the `ScaledObject` CRD exists before `k8s/base/keda-scaledobject.yaml` reconciles.
3. **Sync Wave `2` (`02-infergrid-gpu-prod.yaml`):** Deploys `k8s/overlays/gpu-prod/` (vLLM on NVIDIA L4s, Go `infergrid-router`, headless Service, RBAC, PDBs, and the Wave `3` KEDA `ScaledObject`).

All ArgoCD Applications enable `automated: { prune: true, selfHeal: true }` so manual drift in the cluster is automatically reconciled back to Git `main`.
