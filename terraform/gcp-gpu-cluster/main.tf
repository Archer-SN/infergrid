locals {
  common_labels = {
    project    = var.cluster_name
    managed_by = "terraform"
    component  = "llmops-gpu-cluster"
  }
  ssh_pub_key = trimspace(file(pathexpand(var.ssh_public_key_path)))
}

resource "google_compute_network" "vpc" {
  name                    = "${var.cluster_name}-vpc"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "subnet" {
  name          = "${var.cluster_name}-subnet"
  ip_cidr_range = "10.42.0.0/20"
  region        = var.region
  network       = google_compute_network.vpc.id
}

# Full east-west traffic inside the private cluster subnet (K3s Flannel VXLAN,
# vLLM pod-to-router HTTP/metrics, DCGM :9400, kubelet).
resource "google_compute_firewall" "allow_internal" {
  name    = "${var.cluster_name}-allow-internal"
  network = google_compute_network.vpc.name

  allow {
    protocol = "tcp"
  }
  allow {
    protocol = "udp"
  }
  allow {
    protocol = "icmp"
  }

  source_ranges = [google_compute_subnetwork.subnet.ip_cidr_range]
}

# Operator ingress strictly scoped to operator_cidr (SSH + K3s API for kubectl/port-forward).
resource "google_compute_firewall" "allow_operator" {
  name    = "${var.cluster_name}-allow-operator"
  network = google_compute_network.vpc.name

  allow {
    protocol = "tcp"
    ports    = ["22", "6443"]
  }

  source_ranges = [var.operator_cidr]
  target_tags   = ["infergrid-node"]
}

# Lightweight CPU control-plane node hosting K3s server, Prometheus, Grafana, Jaeger, and router.
resource "google_compute_instance" "control_plane" {
  name         = "${var.cluster_name}-cp-0"
  machine_type = var.control_plane_machine_type
  zone         = var.zone
  tags         = ["infergrid-node", "infergrid-cp"]
  labels       = merge(local.common_labels, { role = "control-plane" })

  boot_disk {
    initialize_params {
      image = var.ubuntu_image
      size  = 50
      type  = "pd-balanced"
    }
  }

  network_interface {
    subnetwork = google_compute_subnetwork.subnet.id
    access_config {}
  }

  metadata = {
    ssh-keys = "${var.ssh_user}:${local.ssh_pub_key}"
  }

  service_account {
    scopes = ["cloud-platform"]
  }
}

# NVIDIA L4 GPU worker nodes (g2-standard-4 includes 1x NVIDIA L4 24GB GDDR6 attached natively).
resource "google_compute_instance" "gpu_worker" {
  count        = var.gpu_worker_count
  name         = "${var.cluster_name}-gpu-${count.index}"
  machine_type = var.gpu_worker_machine_type
  zone         = var.zone
  tags         = ["infergrid-node", "infergrid-gpu"]
  labels       = merge(local.common_labels, { role = "gpu-worker" })

  boot_disk {
    initialize_params {
      image = var.ubuntu_image
      size  = var.gpu_boot_disk_gb
      type  = "pd-balanced"
    }
  }

  network_interface {
    subnetwork = google_compute_subnetwork.subnet.id
    access_config {}
  }

  scheduling {
    # GPU instances require TERMINATE on host maintenance (cannot live-migrate GPU state).
    on_host_maintenance = "TERMINATE"
    automatic_restart   = var.use_spot ? false : true
    provisioning_model  = var.use_spot ? "SPOT" : "STANDARD"
    preemptible         = var.use_spot
  }

  metadata = {
    ssh-keys = "${var.ssh_user}:${local.ssh_pub_key}"
  }

  service_account {
    scopes = ["cloud-platform"]
  }
}

# Auto-generate Ansible inventory so operators never copy/paste ephemeral GCE IPs manually.
resource "local_file" "ansible_inventory" {
  filename        = "${path.module}/../../ansible/inventory/gcp.ini"
  file_permission = "0644"
  content = templatefile("${path.module}/templates/inventory.ini.tftpl", {
    ssh_user      = var.ssh_user
    cp_name       = google_compute_instance.control_plane.name
    cp_public_ip  = google_compute_instance.control_plane.network_interface[0].access_config[0].nat_ip
    cp_private_ip = google_compute_instance.control_plane.network_interface[0].network_ip
    gpu_workers = [
      for idx, inst in google_compute_instance.gpu_worker : {
        name       = inst.name
        public_ip  = inst.network_interface[0].access_config[0].nat_ip
        private_ip = inst.network_interface[0].network_ip
      }
    ]
  })
}
