# CompCars GCP Terraform Infrastructure

Modular Terraform (`>= 1.6`, `google` / `google-beta` `~> 6.0`) for provisioning the full GCP environment behind the two-stage CompCars workflow:

- **Stage 1 (GPU)**: Fine-tuning, SSL, Re-ID, HPO, and embedding extraction (`gpu_profile` presets: `t4`, `l4`, `a100_40gb`, `a100_80gb`, or `custom`; Vertex AI CustomJob).
- **Stage 2 (CPU)**: Dimensionality reduction, graph/FINCH clustering, and forensic CBIR (`c4-standard-16` with `hyperdisk-balanced` or Vertex AI CustomJob).

## Modules

| Module | Purpose |
| --- | --- |
| `modules/apis` | Enables required GCP APIs (`compute`, `storage`, `artifactregistry`, `aiplatform`, `notebooks`, `logging`, `monitoring`, `iam`, `iap`). |
| `modules/network` | Custom VPC, private subnet (`private_ip_google_access`), Cloud Router + NAT, IAP-only SSH firewall (`35.235.240.0/20`). |
| `modules/storage` | Three GCS buckets (`data`, `artifacts` with versioning, `vertex-staging` with lifecycle rules), uniform access & public access prevention. |
| `modules/artifact_registry` | Docker repository with cleanup policies (keep recent tagged, delete stale untagged). |
| `modules/iam` | Least-privilege service accounts for `workload` (VMs & Vertex jobs), `workbench`, and optional `cicd`. |
| `modules/compute_vms` | Toggleable GCE GPU VM (`gpu_profile` presets `t4`/`l4`/`a100_40gb`/`a100_80gb`/`custom` with conditional `guest_accelerator`) and CPU VM (Spot enabled by default), Shielded VM config, startup script installing Docker & `gcsfuse` mounts under `/gcs/<bucket>`. |
| `modules/vertex_ai` | Toggleable managed Vertex AI TensorBoard and Vertex AI Workbench notebook instance (private IP). |
| `modules/mlflow` | Optional internal-only Cloud Run MLflow tracking server (`enable_mlflow_server = false` by default, `$0` idle cost, GCS artifact root). |

## Prerequisites

- Terraform `>= 1.6.0`
- Google Cloud SDK (`gcloud`) authenticated with billing-enabled GCP project permissions
- Docker (for building and pushing images to Artifact Registry)

## Quick Start

### 1. Bootstrap remote state (recommended)

```bash
gcloud storage buckets create gs://YOUR_TFSTATE_BUCKET \
  --project=YOUR_PROJECT_ID \
  --location=us-central1 \
  --uniform-bucket-level-access
gcloud storage buckets update gs://YOUR_TFSTATE_BUCKET --versioning

cp backend.tf.example backend.tf
# Edit backend.tf with your bucket name
```

### 2. Configure variables

```bash
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your project_id, toggles, and sizing
```

### 3. Initialize, plan, and apply

```bash
terraform init
terraform plan -out=tfplan
terraform apply tfplan
```

### 4. Build and push Docker images

From the repository root:

```bash
export GCP_PROJECT_ID="your-gcp-project-id"
export GCP_REGION="us-central1"
./scripts/cloud/build_and_push.sh --target all --tag 4.0.0
```

### 5. Connect to GCE VMs via IAP

Use the output commands printed by `terraform output`:

```bash
terraform output -raw gpu_vm_iap_ssh_command
terraform output -raw cpu_vm_iap_ssh_command
```

Both VMs pre-mount `/gcs/<data_bucket>` and `/gcs/<artifacts_bucket>` via `gcsfuse`.

### 6. Submit Vertex AI Custom Jobs

Inspect ready-to-use values via `terraform output submit_vertex_job_hints`, then run from the repo root:

```bash
# Dry-run Stage 1 (GPU) spec
python scripts/cloud/submit_vertex_job.py \
  --stage stage1 \
  --gpu-profile l4 \
  --project YOUR_PROJECT_ID \
  --region us-central1 \
  --image-uri us-central1-docker.pkg.dev/YOUR_PROJECT_ID/compcars-dev-docker/compcars-gpu:4.0.0 \
  --data-bucket compcars-dev-YOUR_PROJECT_ID-data \
  --artifacts-bucket compcars-dev-YOUR_PROJECT_ID-artifacts \
  --experiment-name resnet50_classification \
  --spot \
  --dry-run
```

## Cost Tips

- Keep `gpu_vm_spot = true` and `cpu_vm_spot = true` for interruptible runs.
- Set `enable_gpu_vm = false` / `enable_cpu_vm = false` when running exclusively on Vertex AI Custom Jobs.
- Keep `enable_vertex_workbench = false` until you need an interactive notebook.
- Stop idle VMs with `gcloud compute instances stop ...` or tear down ephemeral environments with:

```bash
terraform destroy
```

> **Note:** `storage_force_destroy` defaults to `false` to protect datasets and experiment artifacts from accidental deletion.
