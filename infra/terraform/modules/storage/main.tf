variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "location" {
  description = "GCS bucket location."
  type        = string
}

variable "name_prefix" {
  description = "Resource name prefix."
  type        = string
}

variable "force_destroy" {
  description = "Whether terraform destroy may delete non-empty buckets."
  type        = bool
  default     = false
}

resource "google_storage_bucket" "data" {
  name                        = "${var.name_prefix}-${var.project_id}-data"
  project                     = var.project_id
  location                    = var.location
  force_destroy               = var.force_destroy
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  lifecycle_rule {
    action {
      type = "AbortIncompleteMultipartUpload"
    }
    condition {
      age = 7
    }
  }
}

resource "google_storage_bucket" "artifacts" {
  name                        = "${var.name_prefix}-${var.project_id}-artifacts"
  project                     = var.project_id
  location                    = var.location
  force_destroy               = var.force_destroy
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = true
  }

  lifecycle_rule {
    action {
      type = "Delete"
    }
    condition {
      days_since_noncurrent_time = 30
    }
  }

  lifecycle_rule {
    action {
      type = "AbortIncompleteMultipartUpload"
    }
    condition {
      age = 7
    }
  }
}

resource "google_storage_bucket" "vertex_staging" {
  name                        = "${var.name_prefix}-${var.project_id}-vertex-staging"
  project                     = var.project_id
  location                    = var.location
  force_destroy               = var.force_destroy
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  lifecycle_rule {
    action {
      type          = "SetStorageClass"
      storage_class = "NEARLINE"
    }
    condition {
      age = 30
    }
  }

  lifecycle_rule {
    action {
      type = "Delete"
    }
    condition {
      age = 90
    }
  }

  lifecycle_rule {
    action {
      type = "AbortIncompleteMultipartUpload"
    }
    condition {
      age = 7
    }
  }
}

output "data_bucket_name" {
  description = "Data bucket name."
  value       = google_storage_bucket.data.name
}

output "artifacts_bucket_name" {
  description = "Artifacts bucket name."
  value       = google_storage_bucket.artifacts.name
}

output "vertex_staging_bucket_name" {
  description = "Vertex AI staging bucket name."
  value       = google_storage_bucket.vertex_staging.name
}
