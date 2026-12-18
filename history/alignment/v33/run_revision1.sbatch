#!/bin/bash
#SBATCH --job-name=v33-clean-align
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --output=alignment/v33/logs/job-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
kind="$1"
shift
if [[ "$kind" == bank ]]; then
    phase1/envs/models/bin/python -u -m v33.build_bank
else
    cleanup_staging() {
        python3 - <<'PY'
import json, os, shutil
from pathlib import Path
directory = Path('/tmp') / f"researcher_cosmos_{os.environ['SLURM_JOB_ID']}"
proof = directory / 'robot/verified_C0.json'
if proof.exists() and json.loads(proof.read_text())['job_id'] == os.environ['SLURM_JOB_ID']:
    shutil.rmtree(directory)
PY
    }
    trap cleanup_staging EXIT
    phase1/envs/models/bin/python -u -m v6.stage
    export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
    if [[ "$kind" == train ]]; then
        phase1/envs/models/bin/python -u -m v33.train_revision1 "$@"
    elif [[ "$kind" == evaluate ]]; then
        phase1/envs/models/bin/python -u -m v33.evaluate_revision1 "$@"
    else
        exit 2
    fi
fi
