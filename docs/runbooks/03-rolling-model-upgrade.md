# Runbook 03: Safe Rolling Model Upgrade & Rollback

**Applies To:** Upgrading open-weight models (e.g., `Qwen/Qwen2.5-7B-Instruct-AWQ` -> `Qwen/Qwen2.5-14B-Instruct-AWQ` or a newer `vllm/vllm-openai` container tag) on Kubernetes (`k8s/overlays/gpu-prod/`).

---

## 1. Why GPU Model Upgrades Differ From Stateless Web Deployments

On a 2-node single-GPU cluster (`2 × NVIDIA L4`), Kubernetes **cannot** run `maxSurge: 1, maxUnavailable: 0` because no spare 3rd GPU exists — a surge pod stays `Pending` forever, stalling the rollout.

InferGrid's `k8s/overlays/gpu-prod/patch-vllm-gpu.yaml` therefore enforces:
- `strategy.rollingUpdate: { maxUnavailable: 1, maxSurge: 0 }` (upgrades one GPU pod at a time while the remaining GPU pod serves live traffic).
- `terminationGracePeriodSeconds: 60` (drains in-flight SSE streams cleanly before pod termination).
- `startupProbe` with a **5-minute budget** (`60 × 5s`) so model weight loading and CUDA graph capture complete before `/health` marks the pod `Ready` and adds it back to the `vllm-headless` `EndpointSlice`.

---

## 2. Step-by-Step Upgrade Procedure

### Step 1: Pre-Warm Model Weights in Per-Node `hostPath` Cache (Eliminates Download Downtime)
Before updating the Deployment, pre-fetch the target HuggingFace checkpoint into `/var/lib/infergrid/hf-cache` on each GPU worker so pod startup takes ~30 s instead of 3–5 minutes of network download:

```bash
TARGET_MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
for host in <gpu-worker-0-ip> <gpu-worker-1-ip>; do
  ssh "ubuntu@${host}" "sudo docker run --rm -v /var/lib/infergrid/hf-cache:/cache -e HF_HOME=/cache python:3.12-slim \
    sh -c 'pip install -q huggingface_hub && python -c \"from huggingface_hub import snapshot_download; snapshot_download('\''${TARGET_MODEL}'\'')\"'"
done
```

### Step 2: Pause KEDA Scaling Temporarily (Optional on 2-GPU Clusters)
Prevent KEDA from interfering with replica count mid-rollout:
```bash
kubectl -n infergrid annotate scaledobject vllm-kv-queue-scaler autoscaling.keda.sh/paused="true" --overwrite
```

### Step 3: Commit the Manifest Update & Reconcile via GitOps
1. Edit `k8s/overlays/gpu-prod/patch-vllm-gpu.yaml` (`image:` tag and/or `--model`, `--quantization`, `--max-model-len` flags).
2. Validate locally:
   ```bash
   kubectl kustomize k8s/overlays/gpu-prod >/dev/null
   ```
3. Commit and push to `main` (ArgoCD reconciles automatically), or apply directly in lab mode:
   ```bash
   kubectl apply -k k8s/overlays/gpu-prod
   ```

### Step 4: Watch Rollout & Router Topology Convergence
```bash
# Watch one-at-a-time pod replacement
kubectl -n infergrid rollout status deployment/vllm --timeout=600s

# Verify EndpointSlice updates and zero dropped readiness on router
kubectl -n infergrid get endpointslices -l kubernetes.io/service-name=vllm-headless
kubectl -n infergrid logs -l app.kubernetes.io/name=infergrid-router --tail=30
```
During Pod 1 replacement:
- `EndpointSlice` marks Pod 1 `Terminating` -> `infergrid-router` immediately removes Pod 1 from active selection, purges its prefix trie & circuit breaker entries, and routes 100% of new traffic to Pod 2.
- Once new Pod 1 passes `startupProbe` + `readinessProbe`, `EndpointSlice` marks it `Ready: true`, `infergrid-router` begins scraping its `/metrics`, and Kubernetes proceeds to replace Pod 2.

### Step 5: Smoke-Test & Unpause KEDA
```bash
kubectl -n infergrid port-forward svc/infergrid-router 18080:8080 &
PF_PID=$!
sleep 2
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/models
curl --noproxy '*' -fsS -X POST http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${TARGET_MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Say ready.\"}],\"max_tokens\":8}"
kill "${PF_PID}"

kubectl -n infergrid annotate scaledobject vllm-kv-queue-scaler autoscaling.keda.sh/paused-
```

---

## 3. Instant Rollback Procedure

If the new model fails `startupProbe` (OOM, unsupported quantization, missing `hf-token`) or degrades TTFT/TPOT:
- **GitOps path (preferred):** `git revert <upgrade-commit-sha> && git push origin main` — ArgoCD rolls back declaratively.
- **Emergency imperative rollback:**
  ```bash
  kubectl -n infergrid rollout undo deployment/vllm
  kubectl -n infergrid rollout status deployment/vllm --timeout=300s
  ```
