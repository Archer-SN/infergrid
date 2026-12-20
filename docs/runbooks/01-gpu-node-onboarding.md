# Runbook 01: GPU Node Onboarding, Health Verification & XID Error Triage

**Associated Alerts:** `GpuXidErrorDetected` (`observability/prometheus/alert-rules.yaml`)
**Applies To:** GCP `g2-standard-*` NVIDIA L4 workers and bare-metal Ubuntu 24.04 GPU nodes.

---

## 1. Onboarding a New GPU Node

### Automated Path (Recommended)
1. Update `gpu_worker_count` in `terraform/gcp-gpu-cluster/terraform.tfvars` and apply:
   ```bash
   cd terraform/gcp-gpu-cluster
   terraform plan && terraform apply
   ```
   Terraform regenerates `ansible/inventory/gcp.ini` automatically.
2. Run the idempotent Ansible provisioning and verification playbooks:
   ```bash
   cd ../../ansible
   ansible-playbook -i inventory/gcp.ini playbooks/site.yml
   ansible-playbook -i inventory/gcp.ini playbooks/verify-gpu.yml
   ```

### Pre-Flight Verification Checklist
Run all 5 checks before allowing production vLLM pods onto a newly joined node:

```bash
# 1. Confirm NVIDIA driver & persistence daemon on worker
ssh ubuntu@<gpu-node-ip> "nvidia-smi --query-gpu=name,driver_version,memory.total,temperature.gpu,power.draw --format=csv"

# 2. Confirm containerd NVIDIA runtime executes CUDA containers
ssh ubuntu@<gpu-node-ip> "sudo ctr -n k8s.io images ls | head -n 5 && sudo docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L"

# 3. Confirm DCGM Exporter serves GPU telemetry on :9400/metrics
ssh ubuntu@<gpu-node-ip> "curl -fsS http://127.0.0.1:9400/metrics | grep -E '^DCGM_FI_DEV_(GPU_UTIL|FB_USED|XID_ERRORS)'"

# 4. Confirm K3s node has expected label, taint, and allocatable GPU
kubectl get node <node-name> -o jsonpath='{.metadata.labels.accelerator} | {.spec.taints[*].key} | nvidia.com/gpu={.status.allocatable.nvidia\.com/gpu}{"\n"}'
# Expected: nvidia-l4 | nvidia.com/gpu | nvidia.com/gpu=1

# 5. Confirm per-node HuggingFace model cache directory exists and is writable
ssh ubuntu@<gpu-node-ip> "ls -ld /var/lib/infergrid/hf-cache"
```

---

## 2. Responding to `GpuXidErrorDetected`

**Trigger:** `increase(DCGM_FI_DEV_XID_ERRORS[5m]) > 0`

NVIDIA XID errors indicate GPU hardware, PCIe bus, ECC memory, or kernel driver faults. Common critical XIDs in LLM serving:
- **XID 31 / 43:** GPU memory page fault / illegal instruction (often corrupted CUDA kernel or driver mismatch; check vLLM crash logs).
- **XID 48 / 63 / 64 / 94 / 95:** Double-bit ECC / uncorrectable VRAM error or row-remapping failure (**hardware failure — replace VM/GPU**).
- **XID 79:** GPU has fallen off the PCIe bus (**hardware/hypervisor failure — replace VM immediately**).

### Triage & Mitigation Steps
1. **Immediately cordon the affected node** so Kubernetes schedules no new vLLM pods onto it:
   ```bash
   kubectl cordon <node-name>
   ```
2. **Inspect the exact XID code in kernel logs:**
   ```bash
   ssh ubuntu@<gpu-node-ip> "sudo dmesg -T | grep -iE 'NVRM: Xid|nvidia' | tail -n 30"
   ```
3. **Gracefully drain active inference workloads** (respecting `vllm-pdb` where possible; `infergrid-router` automatically stops routing to terminating pods via `EndpointSlice` watch):
   ```bash
   kubectl drain <node-name> --ignore-daemonsets --delete-emptydir-data --grace-period=45
   ```
4. **Remediate based on XID class:**
   - **Transient software XID (31/43):** Inspect `kubectl -n infergrid logs <pod> --previous`, verify driver/vLLM image version alignment, reboot node (`sudo reboot`), re-run `ansible-playbook -i inventory/gcp.ini playbooks/verify-gpu.yml`, then `kubectl uncordon <node-name>`.
   - **Hardware/ECC/PCIe XID (48/63/64/79/94/95):** Taint and replace the GCE VM via Terraform (`terraform taint 'google_compute_instance.gpu_worker[<idx>]' && terraform apply`), then re-run Ansible.

### Recovery Confirmation
- `DCGM_FI_DEV_XID_ERRORS` remains flat (`increase(...[15m]) == 0`).
- Replacement node passes `verify-gpu.yml` and shows `Ready` with `nvidia.com/gpu=1`.
- `infergrid_router_circuit_breaker_state` reports `0` (Closed) for all running vLLM pods.
