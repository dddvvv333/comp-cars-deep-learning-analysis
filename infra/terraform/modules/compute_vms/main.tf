variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "zone" {
  description = "GCP zone for GCE VMs and attached disks."
  type        = string
}

variable "name_prefix" {
  description = "Resource name prefix."
  type        = string
}

variable "subnet_id" {
  description = "Private VPC subnet self-link."
  type        = string
}

variable "service_account_email" {
  description = "Workload service account email attached to VMs."
  type        = string
}

variable "artifact_registry_host" {
  description = "Artifact Registry host (e.g., us-central1-docker.pkg.dev)."
  type        = string
}

variable "data_bucket_name" {
  description = "Data GCS bucket name mounted under /gcs/."
  type        = string
}

variable "artifacts_bucket_name" {
  description = "Artifacts GCS bucket name mounted under /gcs/."
  type        = string
}

variable "enable_gpu_vm" {
  description = "Whether to provision the Stage 1 GPU VM."
  type        = bool
  default     = true
}

variable "gpu_vm_image" {
  description = "Boot disk image family for the Stage 1 GPU VM."
  type        = string
  default     = "projects/deeplearning-platform-release/global/images/family/common-cu124-ubuntu-2204-py310"
}

variable "gpu_vm_machine_type" {
  description = "Machine type for the Stage 1 GPU VM."
  type        = string
  default     = "n1-standard-4"
}

variable "gpu_vm_accelerator_type" {
  description = "GPU accelerator type."
  type        = string
  default     = "nvidia-tesla-t4"
}

variable "gpu_vm_accelerator_count" {
  description = "Number of GPUs to attach."
  type        = number
  default     = 1
}

variable "gpu_vm_spot" {
  description = "Run GPU VM as a Spot VM."
  type        = bool
  default     = true
}

variable "gpu_vm_boot_disk_gb" {
  description = "GPU VM boot disk size in GB."
  type        = number
  default     = 100
}

variable "gpu_vm_data_disk_gb" {
  description = "GPU VM attached scratch disk size in GB (0 to skip)."
  type        = number
  default     = 300
}

variable "enable_cpu_vm" {
  description = "Whether to provision the Stage 2 CPU VM."
  type        = bool
  default     = true
}

variable "cpu_vm_machine_type" {
  description = "Machine type for the Stage 2 CPU VM."
  type        = string
  default     = "c4-standard-16"
}

variable "cpu_vm_spot" {
  description = "Run CPU VM as a Spot VM."
  type        = bool
  default     = true
}

variable "cpu_vm_boot_disk_gb" {
  description = "CPU VM boot disk size in GB."
  type        = number
  default     = 100
}

variable "cpu_vm_data_disk_gb" {
  description = "CPU VM attached scratch disk size in GB (0 to skip)."
  type        = number
  default     = 100
}

variable "region" {
  description = "GCP region used for regional VM resource policies."
  type        = string
  default     = "us-central1"
}

variable "enable_vm_auto_stop" {
  description = "Attach a daily auto-stop schedule policy to provisioned GCE VMs."
  type        = bool
  default     = false
}

variable "vm_stop_schedule" {
  description = "Cron schedule for stopping VMs automatically (e.g., '0 23 * * *')."
  type        = string
  default     = "0 23 * * *"
}

variable "vm_schedule_time_zone" {
  description = "IANA time zone for vm_stop_schedule."
  type        = string
  default     = "UTC"
}

variable "labels" {
  description = "Labels applied to VMs and disks."
  type        = map(string)
  default     = {}
}

locals {
  # C4 machine series requires hyperdisk-balanced (pd-balanced is unsupported).
  cpu_disk_type = startswith(var.cpu_vm_machine_type, "c4-") ? "hyperdisk-balanced" : "pd-balanced"

  # Machine families with built-in GPUs reject an explicit guest_accelerator block.
  gpu_has_builtin_accelerator = (
    startswith(var.gpu_vm_machine_type, "g2-") ||
    startswith(var.gpu_vm_machine_type, "a2-") ||
    startswith(var.gpu_vm_machine_type, "a3-")
  )
  attach_guest_accelerator = !local.gpu_has_builtin_accelerator && var.gpu_vm_accelerator_type != "" && var.gpu_vm_accelerator_count > 0
}

resource "google_compute_resource_policy" "auto_stop" {
  count = var.enable_vm_auto_stop && (var.enable_gpu_vm || var.enable_cpu_vm) ? 1 : 0

  name        = "${var.name_prefix}-vm-auto-stop"
  project     = var.project_id
  region      = var.region
  description = "Daily auto-stop schedule for CompCars GCE VMs."

  instance_schedule_policy {
    vm_stop_schedule {
      schedule = var.vm_stop_schedule
    }
    time_zone = var.vm_schedule_time_zone
  }
}

resource "google_compute_disk" "gpu_data" {
  count = var.enable_gpu_vm && var.gpu_vm_data_disk_gb > 0 ? 1 : 0

  name    = "${var.name_prefix}-gpu-data"
  project = var.project_id
  zone    = var.zone
  type    = "pd-balanced"
  size    = var.gpu_vm_data_disk_gb
  labels  = merge(var.labels, { role = "stage1-gpu" })
}

resource "google_compute_instance" "gpu_vm" {
  count = var.enable_gpu_vm ? 1 : 0

  name         = "${var.name_prefix}-gpu-vm"
  project      = var.project_id
  zone         = var.zone
  machine_type = var.gpu_vm_machine_type
  tags         = ["iap-ssh", "compcars-gpu"]
  labels       = merge(var.labels, { role = "stage1-gpu" })

  allow_stopping_for_update = true
  resource_policies         = var.enable_vm_auto_stop ? [google_compute_resource_policy.auto_stop[0].id] : []

  boot_disk {
    initialize_params {
      image = var.gpu_vm_image
      size  = var.gpu_vm_boot_disk_gb
      type  = "pd-balanced"
    }
  }

  dynamic "attached_disk" {
    for_each = google_compute_disk.gpu_data
    content {
      source      = attached_disk.value.id
      device_name = "gpu-data"
    }
  }

  dynamic "guest_accelerator" {
    for_each = local.attach_guest_accelerator ? [1] : []
    content {
      type  = var.gpu_vm_accelerator_type
      count = var.gpu_vm_accelerator_count
    }
  }

  network_interface {
    subnetwork = var.subnet_id
  }

  scheduling {
    on_host_maintenance         = "TERMINATE"
    provisioning_model          = var.gpu_vm_spot ? "SPOT" : "STANDARD"
    preemptible                 = var.gpu_vm_spot
    automatic_restart           = !var.gpu_vm_spot
    instance_termination_action = var.gpu_vm_spot ? "STOP" : null
  }

  shielded_instance_config {
    enable_secure_boot          = false
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }

  service_account {
    email  = var.service_account_email
    scopes = ["cloud-platform"]
  }

  metadata = {
    enable-oslogin = "TRUE"
  }

  metadata_startup_script = templatefile("${path.module}/templates/vm_startup.sh.tftpl", {
    role                   = "stage1-gpu"
    artifact_registry_host = var.artifact_registry_host
    data_bucket            = var.data_bucket_name
    artifacts_bucket       = var.artifacts_bucket_name
    has_data_disk          = var.gpu_vm_data_disk_gb > 0
    data_disk_device_name  = "gpu-data"
  })
}

resource "google_compute_disk" "cpu_data" {
  count = var.enable_cpu_vm && var.cpu_vm_data_disk_gb > 0 ? 1 : 0

  name    = "${var.name_prefix}-cpu-data"
  project = var.project_id
  zone    = var.zone
  type    = local.cpu_disk_type
  size    = var.cpu_vm_data_disk_gb
  labels  = merge(var.labels, { role = "stage2-cpu" })
}

resource "google_compute_instance" "cpu_vm" {
  count = var.enable_cpu_vm ? 1 : 0

  name         = "${var.name_prefix}-cpu-vm"
  project      = var.project_id
  zone         = var.zone
  machine_type = var.cpu_vm_machine_type
  tags         = ["iap-ssh", "compcars-cpu"]
  labels       = merge(var.labels, { role = "stage2-cpu" })

  allow_stopping_for_update = true
  resource_policies         = var.enable_vm_auto_stop ? [google_compute_resource_policy.auto_stop[0].id] : []

  boot_disk {
    initialize_params {
      image = "projects/ubuntu-os-cloud/global/images/family/ubuntu-2204-lts"
      size  = var.cpu_vm_boot_disk_gb
      type  = local.cpu_disk_type
    }
  }

  dynamic "attached_disk" {
    for_each = google_compute_disk.cpu_data
    content {
      source      = attached_disk.value.id
      device_name = "cpu-data"
    }
  }

  network_interface {
    subnetwork = var.subnet_id
  }

  scheduling {
    on_host_maintenance         = var.cpu_vm_spot ? "TERMINATE" : "MIGRATE"
    provisioning_model          = var.cpu_vm_spot ? "SPOT" : "STANDARD"
    preemptible                 = var.cpu_vm_spot
    automatic_restart           = !var.cpu_vm_spot
    instance_termination_action = var.cpu_vm_spot ? "STOP" : null
  }

  shielded_instance_config {
    enable_secure_boot          = false
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }

  service_account {
    email  = var.service_account_email
    scopes = ["cloud-platform"]
  }

  metadata = {
    enable-oslogin = "TRUE"
  }

  metadata_startup_script = templatefile("${path.module}/templates/vm_startup.sh.tftpl", {
    role                   = "stage2-cpu"
    artifact_registry_host = var.artifact_registry_host
    data_bucket            = var.data_bucket_name
    artifacts_bucket       = var.artifacts_bucket_name
    has_data_disk          = var.cpu_vm_data_disk_gb > 0
    data_disk_device_name  = "cpu-data"
  })
}

output "gpu_vm_name" {
  description = "Stage 1 GPU VM name (null if disabled)."
  value       = var.enable_gpu_vm ? google_compute_instance.gpu_vm[0].name : null
}

output "cpu_vm_name" {
  description = "Stage 2 CPU VM name (null if disabled)."
  value       = var.enable_cpu_vm ? google_compute_instance.cpu_vm[0].name : null
}
