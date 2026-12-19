# syntax=docker/dockerfile:1
#
# ACE-Step 1.5 XL Engine — RunPod Serverless worker image (re-creation v3).
#
# ACE-Step 1.5 XL (ACE Studio + StepFun) is a true audio-to-audio cover
# engine: `src_audio` carries melody/structure, `reference_audio` carries
# timbre/style, with a dedicated `bpm` field and a cover-strength dial.
# This image vendors the upstream ACE-Step-1.5 source (MIT) unmodified,
# bakes the XL-SFT DiT + main components (VAE, Qwen3 embedding, 5Hz LM
# 1.7B) into the image at build time, and wraps the project's own REST
# API server (acestep.api_server) in a RunPod handler.
#
# EVERY download happens where this Dockerfile is built — inside GitHub
# Actions. A cold RunPod worker downloads NOTHING at job time.

FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/app/hf-cache \
    HF_HUB_OFFLINE=1 \
    ACESTEP_CHECKPOINTS_DIR=/app/checkpoints \
    ACESTEP_CONFIG_PATH=acestep-v15-xl-sft \
    ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-1.7B \
    ACESTEP_INIT_LLM=true \
    ACESTEP_DOWNLOAD_SOURCE=hf \
    PATH=/app/.venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common build-essential git curl wget \
        libsndfile1 libsndfile1-dev ffmpeg libffi-dev libssl-dev \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY . /app/

# Reproducible dependency install from the upstream lockfile, plus the
# RunPod SDK for the worker handler.
RUN uv sync --frozen --no-dev --python python3.11 \
    && uv pip install --python /app/.venv/bin/python runpod requests

# ---------------------------------------------------------------------------
# Bake the model weights into the image, here in the build.
#   ACE-Step/Ace-Step1.5            -> checkpoints/ (vae, Qwen3-Embedding,
#                                      acestep-v15-turbo, acestep-5Hz-lm-1.7B)
#   ACE-Step/acestep-v15-xl-sft     -> checkpoints/acestep-v15-xl-sft/
# ---------------------------------------------------------------------------
COPY bake_models.py /app/bake_models.py
RUN HF_HUB_OFFLINE= /app/.venv/bin/python /app/bake_models.py

# ---------------------------------------------------------------------------
# RunPod handler (wraps the local API server)
# ---------------------------------------------------------------------------
COPY handler.py /app/handler.py
RUN /app/.venv/bin/python -c "import runpod, requests, acestep; print('imports ok')"

CMD ["/app/.venv/bin/python", "-u", "/app/handler.py"]
