# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# Base stage: Python 3.12 runtime, system libs, uv, non-root user, entrypoint
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    MPLCONFIGDIR=/tmp/matplotlib \
    HF_HOME=/tmp/huggingface \
    TORCH_HOME=/tmp/torch \
    LOG_FORMAT=json \
    LOG_LEVEL=INFO \
    PATH="/app/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        tini \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 --shell /bin/bash appuser \
    && mkdir -p /app /workspace/data /workspace/experiments /workspace/results /workspace/output \
    && chown -R appuser:appuser /app /workspace

COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh

WORKDIR /app

# ---------------------------------------------------------------------------
# Stage 1 (GPU): PyTorch with CUDA 12.x runtime pinned via uv.lock
# ---------------------------------------------------------------------------
FROM base AS gpu

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

RUN uv sync --frozen --no-dev \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["finetuning", "--help"]

# ---------------------------------------------------------------------------
# Stage 2 (CPU): Lean CPU-only PyTorch wheels (skips multi-GB CUDA packages)
# ---------------------------------------------------------------------------
FROM base AS cpu

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

RUN uv venv /app/.venv \
    && uv pip install --no-cache \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2.0" "torchvision>=0.17.0" \
    && uv pip install --no-cache . \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["embeddings", "--help"]

# ---------------------------------------------------------------------------
# Dev stage: GPU environment plus pytest, ruff, and mypy
# ---------------------------------------------------------------------------
FROM gpu AS dev

USER root

RUN uv sync --frozen \
    && chown -R appuser:appuser /app

USER appuser

CMD ["pytest"]
