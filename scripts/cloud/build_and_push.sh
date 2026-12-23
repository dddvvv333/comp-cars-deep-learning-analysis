#!/usr/bin/env bash
set -euo pipefail

# Build and push CompCars Docker images (gpu / cpu) to GCP Artifact Registry.
#
# Usage:
#   ./scripts/cloud/build_and_push.sh --target all --tag 2.4.0
#   ./scripts/cloud/build_and_push.sh --target cpu --dry-run

TARGET="all"
IMAGE_TAG="${IMAGE_TAG:-2.4.0}"
GCP_PROJECT_ID="${GCP_PROJECT_ID:-}"
GCP_REGION="${GCP_REGION:-us-central1}"
ARTIFACT_REGISTRY_REPO="${ARTIFACT_REGISTRY_REPO:-compcars-docker}"
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $0 [options]

Options:
  --target <gpu|cpu|all>   Image target to build and push (default: all)
  --tag <tag>              Image tag (default: \${IMAGE_TAG:-2.4.0})
  --project <project_id>   GCP project ID (default: \$GCP_PROJECT_ID)
  --region <region>        Artifact Registry region (default: \${GCP_REGION:-us-central1})
  --repo <repo_name>       Artifact Registry repo (default: \${ARTIFACT_REGISTRY_REPO:-compcars-docker})
  --dry-run                Print commands without building or pushing
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET="$2"
            shift 2
            ;;
        --tag)
            IMAGE_TAG="$2"
            shift 2
            ;;
        --project)
            GCP_PROJECT_ID="$2"
            shift 2
            ;;
        --region)
            GCP_REGION="$2"
            shift 2
            ;;
        --repo)
            ARTIFACT_REGISTRY_REPO="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "${GCP_PROJECT_ID}" ]]; then
    echo "Error: GCP_PROJECT_ID must be set via --project or environment variable." >&2
    exit 1
fi

case "${TARGET}" in
    gpu|cpu|all)
        ;;
    *)
        echo "Error: --target must be one of 'gpu', 'cpu', or 'all' (got '${TARGET}')." >&2
        exit 1
        ;;
esac

REGISTRY_HOST="${GCP_REGION}-docker.pkg.dev"
IMAGE_PREFIX="${REGISTRY_HOST}/${GCP_PROJECT_ID}/${ARTIFACT_REGISTRY_REPO}"

run_cmd() {
    echo "+ $*"
    if [[ "${DRY_RUN}" == false ]]; then
        "$@"
    fi
}

build_and_push_target() {
    local target="$1"
    local image_uri="${IMAGE_PREFIX}/compcars-${target}:${IMAGE_TAG}"
    run_cmd docker build --target "${target}" -t "${image_uri}" .
    run_cmd docker push "${image_uri}"
}

run_cmd gcloud auth configure-docker "${REGISTRY_HOST}" --quiet

if [[ "${TARGET}" == "gpu" || "${TARGET}" == "all" ]]; then
    build_and_push_target "gpu"
fi

if [[ "${TARGET}" == "cpu" || "${TARGET}" == "all" ]]; then
    build_and_push_target "cpu"
fi
