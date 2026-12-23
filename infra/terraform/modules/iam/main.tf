variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "name_prefix" {
  description = "Resource name prefix."
  type        = string
}

variable "data_bucket_name" {
  description = "Data GCS bucket name."
  type        = string
}

variable "artifacts_bucket_name" {
  description = "Artifacts GCS bucket name."
  type        = string
}

variable "vertex_staging_bucket_name" {
  description = "Vertex AI staging GCS bucket name."
  type        = string
}

variable "enable_cicd_sa" {
  description = "Whether to create the CI/CD service account."
  type        = bool
  default     = true
}

variable "github_repository" {
  description = "Optional GitHub repo (owner/name) to enable keyless Workload Identity Federation."
  type        = string
  default     = ""
}

locals {
  managed_buckets = {
    data           = var.data_bucket_name
    artifacts      = var.artifacts_bucket_name
    vertex_staging = var.vertex_staging_bucket_name
  }

  workload_project_roles = toset([
    "roles/aiplatform.user",
    "roles/artifactregistry.reader",
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
  ])

  workbench_project_roles = toset([
    "roles/aiplatform.user",
    "roles/artifactregistry.reader",
    "roles/logging.logWriter",
  ])

  cicd_project_roles = toset([
    "roles/aiplatform.user",
    "roles/artifactregistry.writer",
  ])
}

# Workload SA for GCE VMs and Vertex AI Custom Jobs
resource "google_service_account" "workload" {
  account_id   = "${var.name_prefix}-workload"
  display_name = "CompCars Workload (${var.name_prefix})"
  project      = var.project_id
}

resource "google_project_iam_member" "workload_roles" {
  for_each = local.workload_project_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.workload.email}"
}

resource "google_storage_bucket_iam_member" "workload_buckets" {
  for_each = local.managed_buckets

  bucket = each.value
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.workload.email}"
}

# Workbench SA for Vertex AI Workbench instances
resource "google_service_account" "workbench" {
  account_id   = "${var.name_prefix}-workbench"
  display_name = "CompCars Vertex Workbench (${var.name_prefix})"
  project      = var.project_id
}

resource "google_project_iam_member" "workbench_roles" {
  for_each = local.workbench_project_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.workbench.email}"
}

resource "google_storage_bucket_iam_member" "workbench_buckets" {
  for_each = local.managed_buckets

  bucket = each.value
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.workbench.email}"
}

# CI/CD SA (optional) for pushing Docker images and submitting Vertex AI jobs
resource "google_service_account" "cicd" {
  count = var.enable_cicd_sa ? 1 : 0

  account_id   = "${var.name_prefix}-cicd"
  display_name = "CompCars CI/CD (${var.name_prefix})"
  project      = var.project_id
}

resource "google_project_iam_member" "cicd_roles" {
  for_each = var.enable_cicd_sa ? local.cicd_project_roles : toset([])

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.cicd[0].email}"
}

resource "google_service_account_iam_member" "cicd_act_as_workload" {
  count = var.enable_cicd_sa ? 1 : 0

  service_account_id = google_service_account.workload.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.cicd[0].email}"
}

# Optional keyless GitHub Actions Workload Identity Federation (WIF)
resource "google_iam_workload_identity_pool" "github" {
  count = var.enable_cicd_sa && var.github_repository != "" ? 1 : 0

  project                   = var.project_id
  workload_identity_pool_id = "${var.name_prefix}-gh-pool"
  display_name              = "GitHub Actions Pool (${var.name_prefix})"
}

resource "google_iam_workload_identity_pool_provider" "github" {
  count = var.enable_cicd_sa && var.github_repository != "" ? 1 : 0

  project                            = var.project_id
  workload_identity_pool_id          = google_iam_workload_identity_pool.github[0].workload_identity_pool_id
  workload_identity_pool_provider_id = "github-oidc"
  display_name                       = "GitHub OIDC"

  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.actor"      = "assertion.actor"
    "attribute.repository" = "assertion.repository"
  }

  attribute_condition = "assertion.repository == '${var.github_repository}'"

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

resource "google_service_account_iam_member" "cicd_wif_user" {
  count = var.enable_cicd_sa && var.github_repository != "" ? 1 : 0

  service_account_id = google_service_account.cicd[0].name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github[0].name}/attribute.repository/${var.github_repository}"
}

output "workload_sa_email" {
  description = "Workload service account email."
  value       = google_service_account.workload.email
}

output "workbench_sa_email" {
  description = "Workbench service account email."
  value       = google_service_account.workbench.email
}

output "cicd_sa_email" {
  description = "CI/CD service account email (null if disabled)."
  value       = var.enable_cicd_sa ? google_service_account.cicd[0].email : null
}

output "wif_provider_name" {
  description = "GitHub Actions WIF provider resource name (null if disabled)."
  value       = var.enable_cicd_sa && var.github_repository != "" ? google_iam_workload_identity_pool_provider.github[0].name : null
}
