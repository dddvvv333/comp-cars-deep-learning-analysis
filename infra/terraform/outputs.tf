output "network_name" {
  description = "VPC network name."
  value       = module.network.network_name
}

output "subnet_id" {
  description = "Private VPC subnet self-link."
  value       = module.network.subnet_id
}

output "data_bucket_name" {
  description = "GCS bucket name for the CompCars dataset."
  value       = module.storage.data_bucket_name
}

output "artifacts_bucket_name" {
  description = "GCS bucket name for experiments, embeddings, clustering results, and logs."
  value       = module.storage.artifacts_bucket_name
}

output "vertex_staging_bucket_name" {
  description = "GCS bucket name for Vertex AI staging artifacts."
  value       = module.storage.vertex_staging_bucket_name
}

output "artifact_registry_repository_url" {
  description = "Artifact Registry Docker repository base URL."
  value       = module.artifact_registry.repository_url
}

output "workload_service_account_email" {
  description = "Service account email used by GCE VMs and Vertex AI Custom Jobs."
  value       = module.iam.workload_sa_email
}

output "workbench_service_account_email" {
  description = "Service account email used by Vertex AI Workbench."
  value       = module.iam.workbench_sa_email
}

output "cicd_service_account_email" {
  description = "Service account email for CI/CD (null if disabled)."
  value       = module.iam.cicd_sa_email
}

output "wif_provider_name" {
  description = "GitHub Actions WIF provider resource name (null if disabled)."
  value       = module.iam.wif_provider_name
}

output "billing_budget_name" {
  description = "Monthly billing budget resource name (null if disabled)."
  value       = module.finops.budget_name
}

output "gpu_vm_name" {
  description = "Stage 1 GPU GCE VM name (null if disabled)."
  value       = module.compute_vms.gpu_vm_name
}

output "gpu_vm_iap_ssh_command" {
  description = "gcloud IAP SSH command for the Stage 1 GPU VM."
  value       = module.compute_vms.gpu_vm_name != null ? "gcloud compute ssh ${module.compute_vms.gpu_vm_name} --project=${var.project_id} --zone=${var.zone} --tunnel-through-iap" : null
}

output "cpu_vm_name" {
  description = "Stage 2 CPU GCE VM name (null if disabled)."
  value       = module.compute_vms.cpu_vm_name
}

output "cpu_vm_iap_ssh_command" {
  description = "gcloud IAP SSH command for the Stage 2 CPU VM."
  value       = module.compute_vms.cpu_vm_name != null ? "gcloud compute ssh ${module.compute_vms.cpu_vm_name} --project=${var.project_id} --zone=${var.zone} --tunnel-through-iap" : null
}

output "vertex_tensorboard_name" {
  description = "Vertex AI TensorBoard resource name (null if disabled)."
  value       = module.vertex_ai.tensorboard_name
}

output "vertex_workbench_name" {
  description = "Vertex AI Workbench instance name (null if disabled)."
  value       = module.vertex_ai.workbench_name
}

output "vertex_workbench_proxy_uri" {
  description = "Vertex AI Workbench proxy URI (null if disabled)."
  value       = module.vertex_ai.workbench_proxy_uri
}

output "mlflow_tracking_uri" {
  description = "Cloud Run MLflow tracking server URI (null if disabled)."
  value       = module.mlflow.mlflow_tracking_uri
}

output "submit_vertex_job_hints" {
  description = "Reference values for scripts/cloud/submit_vertex_job.py."
  value = {
    project             = var.project_id
    region              = var.region
    data_bucket         = module.storage.data_bucket_name
    artifacts_bucket    = module.storage.artifacts_bucket_name
    service_account     = module.iam.workload_sa_email
    gpu_image_uri       = "${module.artifact_registry.repository_url}/compcars-gpu:4.0.0"
    cpu_image_uri       = "${module.artifact_registry.repository_url}/compcars-cpu:4.0.0"
    tensorboard         = module.vertex_ai.tensorboard_name
    mlflow_tracking_uri = module.mlflow.mlflow_tracking_uri
  }
}
