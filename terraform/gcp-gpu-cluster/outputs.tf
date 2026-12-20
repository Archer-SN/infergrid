output "control_plane_public_ip" {
  description = "External IP of the K3s control-plane node."
  value       = google_compute_instance.control_plane.network_interface[0].access_config[0].nat_ip
}

output "control_plane_private_ip" {
  description = "Internal VPC IP of the K3s control-plane node."
  value       = google_compute_instance.control_plane.network_interface[0].network_ip
}

output "gpu_worker_ips" {
  description = "Map of GPU worker VM names to public and private IPs."
  value = {
    for inst in google_compute_instance.gpu_worker : inst.name => {
      public_ip  = inst.network_interface[0].access_config[0].nat_ip
      private_ip = inst.network_interface[0].network_ip
    }
  }
}

output "ansible_inventory_path" {
  description = "Path to the auto-generated Ansible inventory file."
  value       = local_file.ansible_inventory.filename
}

output "next_steps" {
  description = "Commands to bootstrap the GPU cluster via Ansible after terraform apply."
  value       = <<-EOT
    1. Run Ansible provisioning:
       cd ../../ansible && ansible-playbook -i inventory/gcp.ini playbooks/site.yml
    2. Verify GPU health across workers:
       ansible-playbook -i inventory/gcp.ini playbooks/verify-gpu.yml
    3. Export kubeconfig fetched from control plane:
       export KUBECONFIG=$(pwd)/../../ansible/kubeconfig-gcp.yaml
    4. Teardown immediately after capturing benchmarks to conserve GCP credits:
       terraform destroy
  EOT
}
