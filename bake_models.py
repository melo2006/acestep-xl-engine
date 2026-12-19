#!/usr/bin/env python3
"""Bake ACE-Step 1.5 weights into the image — build time only.

Runs inside the GitHub Actions image build. Layout mirrors the upstream
model_downloader exactly (checkpoints dir = /app/checkpoints):

  ACE-Step/Ace-Step1.5          -> checkpoints/ root (main components:
                                   vae/, Qwen3-Embedding-0.6B/,
                                   acestep-v15-turbo/, acestep-5Hz-lm-1.7B/)
  ACE-Step/acestep-v15-xl-sft   -> checkpoints/acestep-v15-xl-sft/

A cold RunPod worker downloads nothing at job time.
"""
import os
from pathlib import Path

from huggingface_hub import snapshot_download

CKPT = Path(os.environ.get("ACESTEP_CHECKPOINTS_DIR", "/app/checkpoints"))
CKPT.mkdir(parents=True, exist_ok=True)

snapshot_download(repo_id="ACE-Step/Ace-Step1.5", local_dir=str(CKPT))
snapshot_download(repo_id="ACE-Step/acestep-v15-xl-sft",
                  local_dir=str(CKPT / "acestep-v15-xl-sft"))

for needed in ["vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B",
               "acestep-v15-xl-sft"]:
    p = CKPT / needed
    assert p.is_dir() and any(p.iterdir()), f"missing checkpoint dir: {p}"
    print("baked:", needed)
print("bake complete")
