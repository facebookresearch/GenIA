#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.

# The Space's entry point: fetch the model weights, then serve the demo app.
#
# SAM 3D Objects and SAM3 are gated on Hugging Face: the Space needs the secret HF_TOKEN, a
# token of an account whose access to both was granted. With persistent storage (/data)
# the weights outlive a restart; visitors' uploads and runs never go there (the app keeps
# them per session, in a temporary folder, and deletes them when the session ends). The
# recorded examples are fetched when first played (method.REPLAYS_URL).
set -e
eval "$("$HOME/conda/bin/conda" shell.bash hook)"
conda activate genia
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ -d /data ] && [ -w /data ]; then
    export HF_HOME=/data/huggingface TORCH_HOME=/data/torch
fi
WORK=$(mktemp -d)

python -m genia.core.download_weights --no-actionmesh
exec python demo/app.py --work-dir "$WORK"
