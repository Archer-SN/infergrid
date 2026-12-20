variable "project_id" {
  description = "GCP Project ID where the ephemeral InferGrid GPU cluster will be provisioned."
  type        = string
}

variable "region" {
  description = "GCP region for VPC subnet and regional resources."
  type        = string
  default     = "asia-southeast1"
}

variable "zone" {
  description = "GCP zone with NVIDIA L4 (g2-standard-*) GPU availability."
  type        = string
  default     = "asia-southeast1-a"
}

variable "cluster_name" {
  description = "Prefix applied to VPC, firewall, and Compute Engine resources."
  type        = string
  default     = "infergrid"
}

variable "operator_cidr" {
  description = "CIDR allowed to reach SSH (22) and K3s API (6443). Restrict to your public IP (/32)."
  type        = string

  validation {
    condition     = can(cidrhost(var.operator_cidr, 0))
    error_message = "operator_cidr must be a valid CIDR block (e.g. '203.0.113.10/32')."
  }
}

variable "ssh_user" {
  description = "Linux username configured in GCE metadata SSH keys and Ansible inventory."
  type        = string
  default     = "ubuntu"
}

variable "ssh_public_key_path" {
  description = "Path to the operator's SSH public key injected into GCE instance metadata."
  type        = string
  default     = "~/.ssh/id_ed25519.pub"
}

variable "control_plane_machine_type" {
  description = "CPU-only machine type for the K3s control plane, Prometheus, Grafana, and Go router."
  type        = string
  default     = "e2-standard-2"
}

variable "gpu_worker_count" {
  description = "Number of single-GPU NVIDIA L4 worker VMs (default 2 for multi-replica prefix routing)."
  type        = number
  default     = 2

  validation {
    condition     = var.gpu_worker_count >= 1 && var.gpu_worker_count <= 4
    error_message = "gpu_worker_count must be between 1 and 4 for the ephemeral lab cluster."
  }
}

variable "gpu_worker_machine_type" {
  description = "GCE machine type for GPU workers (g2-standard-4 includes 1x NVIDIA L4 24GB GDDR6)."
  type        = string
  default     = "g2-standard-4"
}

variable "use_spot" {
  description = "Provision GPU workers as GCP Spot VMs (~60-70% lower hourly cost for ephemeral benchmarking)."
  type        = bool
  default     = true
}

variable "gpu_boot_disk_gb" {
  description = "Balanced PD boot disk size (GB) for Ubuntu, CUDA drivers, vLLM image, and HF model cache."
  type        = number
  default     = 100
}

variable "ubuntu_image" {
  description = "Ubuntu 24.04 LTS GCE image family."
  type        = string
  default     = "ubuntu-os-cloud/ubuntu-2404-lts-amd64"
}
