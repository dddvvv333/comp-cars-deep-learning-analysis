variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "region" {
  description = "GCP region for the Cloud Run MLflow tracking server."
  type        = string
}

variable "name_prefix" {
  description = "Resource name prefix."
  type        = string
}

variable "enable_mlflow_server" {
  description = "Whether to provision the internal-only Cloud Run MLflow tracking server."
  type        = bool
  default     = false
}

variable "mlflow_image" {
  description = "Container image URI for MLflow server."
  type        = string
}

variable "service_account_email" {
  description = "Service account email used by the Cloud Run MLflow service."
  type        = string
}

variable "artifacts_bucket_name" {
  description = "GCS bucket name used as MLflow default artifact root."
  type        = string
}

variable "labels" {
  description = "Labels applied to the Cloud Run service."
  type        = map(string)
  default     = {}
}

resource "google_cloud_run_v2_service" "mlflow" {
  count = var.enable_mlflow_server ? 1 : 0

  name     = "${var.name_prefix}-mlflow"
  project  = var.project_id
  location = var.region
  ingress  = "INGRESS_TRAFFIC_INTERNAL_ONLY"
  labels   = merge(var.labels, { role = "mlflow-tracking" })

  template {
    service_account = var.service_account_email

    scaling {
      min_instance_count = 0
      max_instance_count = 1
    }

    containers {
      image = var.mlflow_image
      args = [
        "mlflow",
        "server",
        "--host",
        "0.0.0.0",
        "--port",
        "5000",
        "--backend-store-uri",
        "sqlite:////tmp/mlflow.db",
        "--default-artifact-root",
        "gs://${var.artifacts_bucket_name}/mlflow-artifacts",
      ]

      ports {
        container_port = 5000
      }
    }
  }
}

output "mlflow_tracking_uri" {
  description = "Cloud Run MLflow tracking server URI (null if disabled)."
  value       = var.enable_mlflow_server ? google_cloud_run_v2_service.mlflow[0].uri : null
}
