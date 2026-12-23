variable "project_id" {
  description = "GCP project ID scoped to the budget."
  type        = string
}

variable "name_prefix" {
  description = "Resource name prefix."
  type        = string
}

variable "billing_account_id" {
  description = "GCP billing account ID (leave empty to disable budget creation)."
  type        = string
  default     = ""
}

variable "monthly_budget_amount_usd" {
  description = "Monthly project budget alert amount in USD."
  type        = number
  default     = 100
}

resource "google_billing_budget" "project_monthly" {
  count = var.billing_account_id != "" ? 1 : 0

  billing_account = var.billing_account_id
  display_name    = "${var.name_prefix} monthly budget"

  budget_filter {
    projects = ["projects/${var.project_id}"]
  }

  amount {
    specified_amount {
      currency_code = "USD"
      units         = tostring(var.monthly_budget_amount_usd)
    }
  }

  threshold_rules {
    threshold_percent = 0.5
  }

  threshold_rules {
    threshold_percent = 0.8
  }

  threshold_rules {
    threshold_percent = 1.0
  }
}

output "budget_name" {
  description = "Billing budget resource name (null if disabled)."
  value       = var.billing_account_id != "" ? google_billing_budget.project_monthly[0].name : null
}
