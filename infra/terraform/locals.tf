locals {
  name_prefix = "${var.name_prefix}-${var.environment}"

  common_labels = merge(
    {
      app         = "compcars"
      environment = var.environment
      managed_by  = "terraform"
    },
    var.labels,
  )

  gpu_profiles = {
    t4 = {
      machine_type      = "n1-standard-4"
      accelerator_type  = "nvidia-tesla-t4"
      accelerator_count = 1
      data_disk_gb      = 300
    }
    l4 = {
      machine_type      = "g2-standard-8"
      accelerator_type  = "nvidia-l4"
      accelerator_count = 1
      data_disk_gb      = 300
    }
    a100_40gb = {
      machine_type      = "a2-highgpu-1g"
      accelerator_type  = "nvidia-tesla-a100"
      accelerator_count = 1
      data_disk_gb      = 400
    }
    a100_80gb = {
      machine_type      = "a2-ultragpu-1g"
      accelerator_type  = "nvidia-a100-80gb"
      accelerator_count = 1
      data_disk_gb      = 500
    }
  }

  resolved_gpu_machine_type      = var.gpu_profile == "custom" ? var.gpu_vm_machine_type : local.gpu_profiles[var.gpu_profile].machine_type
  resolved_gpu_accelerator_type  = var.gpu_profile == "custom" ? var.gpu_vm_accelerator_type : local.gpu_profiles[var.gpu_profile].accelerator_type
  resolved_gpu_accelerator_count = var.gpu_profile == "custom" ? var.gpu_vm_accelerator_count : local.gpu_profiles[var.gpu_profile].accelerator_count
  resolved_gpu_data_disk_gb      = var.gpu_profile == "custom" ? var.gpu_vm_data_disk_gb : local.gpu_profiles[var.gpu_profile].data_disk_gb

  required_apis = concat(
    [
      "aiplatform.googleapis.com",
      "artifactregistry.googleapis.com",
      "cloudresourcemanager.googleapis.com",
      "compute.googleapis.com",
      "iam.googleapis.com",
      "iap.googleapis.com",
      "logging.googleapis.com",
      "monitoring.googleapis.com",
      "notebooks.googleapis.com",
      "storage.googleapis.com",
    ],
    var.enable_mlflow_server ? ["run.googleapis.com"] : [],
  )
}
