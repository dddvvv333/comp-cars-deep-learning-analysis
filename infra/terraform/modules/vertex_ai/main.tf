variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "region" {
  description = "GCP region for Vertex AI TensorBoard."
  type        = string
}

variable "zone" {
  description = "GCP zone for Vertex AI Workbench."
  type        = string
}

variable "name_prefix" {
  description = "Resource name prefix."
  type        = string
}

variable "network_id" {
  description = "VPC network self-link."
  type        = string
}

variable "subnet_id" {
  description = "Private VPC subnet self-link."
  type        = string
}

variable "service_account_email" {
  description = "Workbench service account email."
  type        = string
}

variable "enable_tensorboard" {
  description = "Whether to provision a managed Vertex AI TensorBoard."
  type        = bool
  default     = true
}

variable "enable_workbench" {
  description = "Whether to provision a Vertex AI Workbench instance."
  type        = bool
  default     = false
}

variable "workbench_machine_type" {
  description = "Machine type for the Workbench instance."
  type        = string
  default     = "n1-standard-4"
}

variable "workbench_enable_gpu" {
  description = "Attach a GPU accelerator to the Workbench instance."
  type        = bool
  default     = false
}

variable "workbench_accelerator_type" {
  description = "Accelerator type when workbench_enable_gpu is true."
  type        = string
  default     = "NVIDIA_TESLA_T4"
}

variable "workbench_accelerator_count" {
  description = "Accelerator count when workbench_enable_gpu is true."
  type        = number
  default     = 1
}

variable "labels" {
  description = "Labels applied to Vertex AI resources."
  type        = map(string)
  default     = {}
}

resource "google_vertex_ai_tensorboard" "main" {
  count = var.enable_tensorboard ? 1 : 0

  display_name = "${var.name_prefix}-tensorboard"
  description  = "Managed TensorBoard for CompCars Stage 1 experiments."
  project      = var.project_id
  region       = var.region
  labels       = var.labels
}

resource "google_workbench_instance" "main" {
  count = var.enable_workbench ? 1 : 0

  name     = "${var.name_prefix}-workbench"
  location = var.zone
  project  = var.project_id
  labels   = var.labels

  gce_setup {
    machine_type      = var.workbench_machine_type
    disable_public_ip = true

    network_interfaces {
      network  = var.network_id
      subnet   = var.subnet_id
      nic_type = "VIRTIO_NET"
    }

    service_accounts {
      email = var.service_account_email
    }

    dynamic "accelerator_configs" {
      for_each = var.workbench_enable_gpu ? [1] : []
      content {
        type       = var.workbench_accelerator_type
        core_count = var.workbench_accelerator_count
      }
    }
  }
}

output "tensorboard_name" {
  description = "Vertex AI TensorBoard resource name (null if disabled)."
  value       = var.enable_tensorboard ? google_vertex_ai_tensorboard.main[0].id : null
}

output "workbench_name" {
  description = "Vertex AI Workbench instance name (null if disabled)."
  value       = var.enable_workbench ? google_workbench_instance.main[0].name : null
}

output "workbench_proxy_uri" {
  description = "Vertex AI Workbench proxy URI (null if disabled)."
  value       = var.enable_workbench ? google_workbench_instance.main[0].proxy_uri : null
}
