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

  required_apis = [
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
  ]
}
