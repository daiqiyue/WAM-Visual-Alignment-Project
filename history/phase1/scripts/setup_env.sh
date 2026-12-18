#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python -m venv phase1/envs/models
export PIP_NO_CACHE_DIR=1
export TMPDIR="$PWD/phase1/envs/tmp"
mkdir -p "$TMPDIR"
phase1/envs/models/bin/python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
phase1/envs/models/bin/python -m pip install -r phase1/configs/inference-requirements.txt
phase1/envs/models/bin/python -m pip freeze > phase1/evidence/model-environment.lock.txt
