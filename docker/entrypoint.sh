#!/usr/bin/env bash
set -euo pipefail

# Ensure writable cache directories for non-root execution (e.g., matplotlib, HF, torch).
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export HF_HOME="${HF_HOME:-/tmp/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/tmp/torch}"
mkdir -p "${MPLCONFIGDIR}" "${HF_HOME}" "${TORCH_HOME}"

LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/workspace/data}"
LOCAL_OUTPUT_DIR="${LOCAL_OUTPUT_DIR:-/workspace/output}"

# Download dataset/artifacts from GCS unless already mounted via Vertex AI /gcs/ FUSE.
if [[ -n "${GCS_DATA_URI:-}" ]]; then
    if [[ "${LOCAL_DATA_DIR}" == /gcs/* ]]; then
        echo "Skipping GCS download because LOCAL_DATA_DIR uses a FUSE mount: ${LOCAL_DATA_DIR}" >&2
    else
        python -m src.utils.gcs download "${GCS_DATA_URI}" "${LOCAL_DATA_DIR}"
    fi
fi

# Optionally stage dataset from FUSE/network storage into fast local scratch disk.
if [[ -n "${STAGE_LOCAL_DIR:-}" && -d "${LOCAL_DATA_DIR}" ]]; then
    python -c "from src.utils.gcs import stage_dataset_to_local; stage_dataset_to_local('${LOCAL_DATA_DIR}', '${STAGE_LOCAL_DIR}')"
    export COMPCARS_DATA_ROOT="${STAGE_LOCAL_DIR}"
fi

# Upload outputs (including run.log, events.jsonl, metrics.jsonl) on exit when configured.
upload_outputs() {
    local exit_code=$?
    if [[ -n "${GCS_OUTPUT_URI:-}" && -d "${LOCAL_OUTPUT_DIR}" ]]; then
        if [[ -n "$(ls -A "${LOCAL_OUTPUT_DIR}" 2>/dev/null || true)" ]]; then
            python -m src.utils.gcs upload "${LOCAL_OUTPUT_DIR}" "${GCS_OUTPUT_URI}" || true
        fi
    fi
    return "${exit_code}"
}

if [[ -n "${GCS_OUTPUT_URI:-}" ]]; then
    mkdir -p "${LOCAL_OUTPUT_DIR}"
    trap upload_outputs EXIT
fi

if [[ $# -eq 0 ]]; then
    echo "Usage: entrypoint.sh {finetuning|embeddings|hpo|<command>} [args...]" >&2
    exit 1
fi

subcommand="$1"
shift

case "${subcommand}" in
    finetuning)
        python -m scripts.pipeline.finetuning "$@"
        ;;
    embeddings)
        python -m scripts.pipeline.embeddings "$@"
        ;;
    hpo)
        python -m scripts.pipeline.hpo "$@"
        ;;
    *)
        "${subcommand}" "$@"
        ;;
esac
