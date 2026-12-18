#!/bin/bash
#SBATCH --job-name=v24-corrected-canonical
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --no-requeue
#SBATCH --output=alignment/v24/semantic_visibility_fix3/correction1/jobs/policy-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
export LIBERO_CONFIG_PATH="$PWD/alignment/configs/libero_plus"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cleanup_staging() {
 python3 - <<'PY'
import json,os,shutil
from pathlib import Path
job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
directory=Path('/tmp')/f'researcher_cosmos_{job}';proof=directory/'robot/verified_C0.json'
if proof.exists():
 assert json.loads(proof.read_text())['job_id']==job
 shutil.rmtree(directory)
PY
}
trap cleanup_staging EXIT
python3 -u -m v24.semantic_visibility_fix3.correction1.batch --check-only "$@"
phase1/envs/models/bin/python -u -m v21.gpu_health
phase1/envs/models/bin/python -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -u -m v24.semantic_visibility_fix3.correction1.batch "$@"
