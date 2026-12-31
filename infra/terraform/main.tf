module "apis" {
  source = "./modules/apis"

  project_id = var.project_id
  apis       = local.required_apis
}

module "network" {
  source = "./modules/network"

  project_id  = var.project_id
  region      = var.region
  name_prefix = local.name_prefix
  subnet_cidr = var.subnet_cidr

  depends_on = [module.apis]
}

module "storage" {
  source = "./modules/storage"

  project_id    = var.project_id
  location      = var.storage_location != "" ? var.storage_location : var.region
  name_prefix   = local.name_prefix
  force_destroy = var.storage_force_destroy

  depends_on = [module.apis]
}

module "artifact_registry" {
  source = "./modules/artifact_registry"

  project_id    = var.project_id
  region        = var.region
  repository_id = "${local.name_prefix}-docker"
  keep_count    = var.artifact_keep_count

  depends_on = [module.apis]
}

module "iam" {
  source = "./modules/iam"

  project_id                 = var.project_id
  name_prefix                = local.name_prefix
  data_bucket_name           = module.storage.data_bucket_name
  artifacts_bucket_name      = module.storage.artifacts_bucket_name
  vertex_staging_bucket_name = module.storage.vertex_staging_bucket_name
  enable_cicd_sa             = var.enable_cicd_service_account
  github_repository          = var.github_repository

  depends_on = [module.apis, module.storage]
}

module "compute_vms" {
  source = "./modules/compute_vms"

  project_id  = var.project_id
  region      = var.region
  zone        = var.zone
  name_prefix = local.name_prefix

  subnet_id              = module.network.subnet_id
  service_account_email  = module.iam.workload_sa_email
  artifact_registry_host = "${var.region}-docker.pkg.dev"
  data_bucket_name       = module.storage.data_bucket_name
  artifacts_bucket_name  = module.storage.artifacts_bucket_name

  enable_vm_auto_stop   = var.enable_vm_auto_stop
  vm_stop_schedule      = var.vm_stop_schedule
  vm_schedule_time_zone = var.vm_schedule_time_zone

  enable_gpu_vm            = var.enable_gpu_vm
  gpu_vm_machine_type      = local.resolved_gpu_machine_type
  gpu_vm_accelerator_type  = local.resolved_gpu_accelerator_type
  gpu_vm_accelerator_count = local.resolved_gpu_accelerator_count
  gpu_vm_spot              = var.gpu_vm_spot
  gpu_vm_boot_disk_gb      = var.gpu_vm_boot_disk_gb
  gpu_vm_data_disk_gb      = local.resolved_gpu_data_disk_gb

  enable_cpu_vm       = var.enable_cpu_vm
  cpu_vm_machine_type = var.cpu_vm_machine_type
  cpu_vm_spot         = var.cpu_vm_spot
  cpu_vm_boot_disk_gb = var.cpu_vm_boot_disk_gb
  cpu_vm_data_disk_gb = var.cpu_vm_data_disk_gb

  labels = local.common_labels

  depends_on = [module.apis, module.network, module.iam, module.artifact_registry]
}

module "vertex_ai" {
  source = "./modules/vertex_ai"

  project_id  = var.project_id
  region      = var.region
  zone        = var.zone
  name_prefix = local.name_prefix

  network_id            = module.network.network_id
  subnet_id             = module.network.subnet_id
  service_account_email = module.iam.workbench_sa_email

  enable_tensorboard = var.enable_vertex_tensorboard
  enable_workbench   = var.enable_vertex_workbench

  workbench_machine_type      = var.workbench_machine_type
  workbench_enable_gpu        = var.workbench_enable_gpu
  workbench_accelerator_type  = var.workbench_accelerator_type
  workbench_accelerator_count = var.workbench_accelerator_count

  labels = local.common_labels

  depends_on = [module.apis, module.network, module.iam]
}

module "finops" {
  source = "./modules/finops"

  project_id                = var.project_id
  name_prefix               = local.name_prefix
  billing_account_id        = var.billing_account_id
  monthly_budget_amount_usd = var.monthly_budget_amount_usd
}

module "mlflow" {
  source = "./modules/mlflow"

  project_id            = var.project_id
  region                = var.region
  name_prefix           = local.name_prefix
  enable_mlflow_server  = var.enable_mlflow_server
  mlflow_image          = var.mlflow_image
  service_account_email = module.iam.workload_sa_email
  artifacts_bucket_name = module.storage.artifacts_bucket_name
  labels                = local.common_labels

  depends_on = [module.apis, module.storage, module.iam]
}
