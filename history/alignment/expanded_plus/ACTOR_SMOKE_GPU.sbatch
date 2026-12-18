#!/bin/bash
#SBATCH --job-name=plus-long-actor-transport
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/expanded_plus/actor-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/lib64/ImageMagick-6"
phase1/envs/models/bin/python -B -c 'from expanded_plus.rollout_smoke import exposed_fixtures; print([x["case_id"] for x in exposed_fixtures()])'
phase1/envs/models/bin/python -B -c 'import torch; assert torch.cuda.is_available() and float(torch.ones(32,device="cuda").sum())==32'
cleanup_staging() {
python3 - <<'PY'
import json, os, shutil
from pathlib import Path
p = Path('/tmp') / f"researcher_cosmos_{os.environ['SLURM_JOB_ID']}"
proof = p / 'robot/verified_C0.json'
if proof.exists() and json.loads(proof.read_text())['job_id'] == os.environ['SLURM_JOB_ID']:
    shutil.rmtree(p)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -B -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -B -u -m expanded_plus.rollout_smoke
