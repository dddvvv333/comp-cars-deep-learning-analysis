variable "project_id" {
  description = "GCP project ID where CompCars infrastructure will be provisioned."
  type        = string

  validation {
    condition     = length(trimspace(var.project_id)) > 0
    error_message = "project_id must be a non-empty GCP project ID."
  }
}

variable "region" {
  description = "Default GCP region for regional resources (VPC subnet, GCS, Artifact Registry, Vertex AI)."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "Default GCP zone for zonal compute resources (GCE VMs, Vertex AI Workbench)."
  type        = string
  default     = "us-central1-a"
}

variable "environment" {
  description = "Environment name used in resource naming and labels (e.g., dev, staging, prod)."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod."
  }
}

variable "name_prefix" {
  description = "Short lowercase prefix for naming GCP resources."
  type        = string
  default     = "compcars"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{1,16}$", var.name_prefix))
    error_message = "name_prefix must start with a lowercase letter and contain only lowercase letters, digits, or hyphens (2-17 chars)."
  }
}

variable "labels" {
  description = "Additional labels merged onto all GCP resources."
  type        = map(string)
  default     = {}
}

# ---------------------------------------------------------------------------
# Feature toggles
# ---------------------------------------------------------------------------
variable "enable_gpu_vm" {
  description = "Provision a GCE GPU VM for interactive Stage 1 training and embedding extraction."
  type        = bool
  default     = true
}

variable "enable_cpu_vm" {
  description = "Provision a GCE CPU VM for interactive Stage 2 dimensionality reduction and clustering."
  type        = bool
  default     = true
}

variable "enable_vertex_workbench" {
  description = "Provision a Vertex AI Workbench notebook instance."
  type        = bool
  default     = false
}

variable "enable_vertex_tensorboard" {
  description = "Provision a managed Vertex AI TensorBoard instance."
  type        = bool
  default     = true
}

variable "enable_cicd_service_account" {
  description = "Provision a dedicated CI/CD service account for pushing images and submitting Vertex AI jobs."
  type        = bool
  default     = true
}

# ---------------------------------------------------------------------------
# Storage & Artifact Registry
# ---------------------------------------------------------------------------
variable "storage_location" {
  description = "GCS bucket location (defaults to var.region when empty)."
  type        = string
  default     = ""
}

variable "storage_force_destroy" {
  description = "Allow terraform destroy to delete non-empty GCS buckets (keep false in prod)."
  type        = bool
  default     = false
}

variable "artifact_keep_count" {
  description = "Number of most recent tagged Docker image versions to retain per package in Artifact Registry."
  type        = number
  default     = 10

  validation {
    condition     = var.artifact_keep_count >= 1
    error_message = "artifact_keep_count must be at least 1."
  }
}

# ---------------------------------------------------------------------------
# Networking
# ---------------------------------------------------------------------------
variable "subnet_cidr" {
  description = "CIDR block for the primary private VPC subnet."
  type        = string
  default     = "10.10.0.0/24"
}

# ---------------------------------------------------------------------------
# GCE Compute VMs (Stage 1 GPU & Stage 2 CPU)
# ---------------------------------------------------------------------------
variable "gpu_profile" {
  description = "Stage 1 GPU VM sizing preset (t4, l4, a100_40gb, a100_80gb, or custom)."
  type        = string
  default     = "t4"

  validation {
    condition     = contains(["t4", "l4", "a100_40gb", "a100_80gb", "custom"], var.gpu_profile)
    error_message = "gpu_profile must be one of: t4, l4, a100_40gb, a100_80gb, custom."
  }
}

variable "gpu_vm_machine_type" {
  description = "Machine type for the Stage 1 GPU GCE VM."
  type        = string
  default     = "n1-standard-4"
}

variable "gpu_vm_accelerator_type" {
  description = "Accelerator type attached to the Stage 1 GPU VM."
  type        = string
  default     = "nvidia-tesla-t4"
}

variable "gpu_vm_accelerator_count" {
  description = "Number of GPUs attached to the Stage 1 GPU VM."
  type        = number
  default     = 1

  validation {
    condition     = var.gpu_vm_accelerator_count >= 1
    error_message = "gpu_vm_accelerator_count must be at least 1."
  }
}

variable "gpu_vm_spot" {
  description = "Run the Stage 1 GPU VM as a Spot VM to reduce cost."
  type        = bool
  default     = true
}

variable "gpu_vm_boot_disk_gb" {
  description = "Boot disk size (GB) for the Stage 1 GPU VM."
  type        = number
  default     = 100
}

variable "gpu_vm_data_disk_gb" {
  description = "Attached scratch pd-balanced disk size (GB) for the Stage 1 GPU VM."
  type        = number
  default     = 300
}

variable "cpu_vm_machine_type" {
  description = "Machine type for the Stage 2 CPU GCE VM (c4-* automatically uses hyperdisk-balanced)."
  type        = string
  default     = "c4-standard-16"
}

variable "cpu_vm_spot" {
  description = "Run the Stage 2 CPU VM as a Spot VM to reduce cost."
  type        = bool
  default     = true
}

variable "cpu_vm_boot_disk_gb" {
  description = "Boot disk size (GB) for the Stage 2 CPU VM."
  type        = number
  default     = 100
}

variable "cpu_vm_data_disk_gb" {
  description = "Attached scratch data disk size (GB) for the Stage 2 CPU VM (0 to omit)."
  type        = number
  default     = 100
}

# ---------------------------------------------------------------------------
# Vertex AI Workbench
# ---------------------------------------------------------------------------
variable "workbench_machine_type" {
  description = "Machine type for the Vertex AI Workbench instance."
  type        = string
  default     = "n1-standard-4"
}

variable "workbench_enable_gpu" {
  description = "Attach a GPU accelerator to the Vertex AI Workbench instance."
  type        = bool
  default     = false
}

variable "workbench_accelerator_type" {
  description = "Accelerator type for Workbench when workbench_enable_gpu is true."
  type        = string
  default     = "NVIDIA_TESLA_T4"
}

variable "workbench_accelerator_count" {
  description = "Number of accelerators for Workbench when workbench_enable_gpu is true."
  type        = number
  default     = 1
}

# ---------------------------------------------------------------------------
# Security (WIF) & FinOps
# ---------------------------------------------------------------------------
variable "github_repository" {
  description = "Optional GitHub repo (owner/name) to enable keyless Workload Identity Federation for CI/CD."
  type        = string
  default     = ""
}

variable "enable_vm_auto_stop" {
  description = "Attach a daily auto-stop schedule policy to GCE GPU/CPU VMs."
  type        = bool
  default     = false
}

variable "vm_stop_schedule" {
  description = "Cron schedule for stopping GCE VMs automatically."
  type        = string
  default     = "0 23 * * *"
}

variable "vm_schedule_time_zone" {
  description = "IANA time zone for vm_stop_schedule."
  type        = string
  default     = "UTC"
}

variable "billing_account_id" {
  description = "Optional GCP billing account ID for monthly budget alerts (empty disables budget resource)."
  type        = string
  default     = ""
}

variable "monthly_budget_amount_usd" {
  description = "Monthly project budget alert threshold amount in USD."
  type        = number
  default     = 100
}

# ---------------------------------------------------------------------------
# Optional MLflow tracking server (Cloud Run, $0 idle cost when disabled)
# ---------------------------------------------------------------------------
variable "enable_mlflow_server" {
  description = "Provision an internal-only Cloud Run MLflow tracking server backed by GCS artifacts."
  type        = bool
  default     = false
}

variable "mlflow_image" {
  description = "Container image URI for the optional Cloud Run MLflow tracking server."
  type        = string
  default     = "ghcr.io/mlflow/mlflow:v2.19.0"
}
