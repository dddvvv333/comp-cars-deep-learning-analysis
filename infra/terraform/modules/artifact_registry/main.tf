variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "region" {
  description = "Artifact Registry region."
  type        = string
}

variable "repository_id" {
  description = "Artifact Registry Docker repository ID."
  type        = string
}

variable "keep_count" {
  description = "Number of most recent tagged versions to keep per package."
  type        = number
  default     = 10
}

resource "google_artifact_registry_repository" "docker" {
  project       = var.project_id
  location      = var.region
  repository_id = var.repository_id
  description   = "Docker images for CompCars Stage 1 (GPU) and Stage 2 (CPU) pipelines."
  format        = "DOCKER"

  cleanup_policies {
    id     = "keep-recent-tagged"
    action = "KEEP"

    most_recent_versions {
      keep_count = var.keep_count
    }
  }

  cleanup_policies {
    id     = "delete-stale-untagged"
    action = "DELETE"

    condition {
      tag_state  = "UNTAGGED"
      older_than = "1209600s" # 14 days
    }
  }
}

output "repository_url" {
  description = "Full Docker repository URL for image pushes and pulls."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.docker.repository_id}"
}

output "repository_id" {
  description = "Artifact Registry repository ID."
  value       = google_artifact_registry_repository.docker.repository_id
}
