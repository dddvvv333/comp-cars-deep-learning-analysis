variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "apis" {
  description = "List of Google Cloud APIs to enable."
  type        = list(string)
}

resource "google_project_service" "enabled" {
  for_each = toset(var.apis)

  project                    = var.project_id
  service                    = each.value
  disable_on_destroy         = false
  disable_dependent_services = false
}

output "enabled_apis" {
  description = "Set of enabled API service names."
  value       = sort(keys(google_project_service.enabled))
}
