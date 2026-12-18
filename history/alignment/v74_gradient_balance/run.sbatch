#!/bin/bash
#SBATCH --job-name=v74-gradient-balance
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v74_gradient_balance/diagnose-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cleanup_staging() {
python3 - <<'PY'
import os,json,pathlib,shutil
p=pathlib.Path('/tmp')/f"researcher_cosmos_{os.environ['SLURM_JOB_ID']}"
f=p/'robot/verified_C0.json'
if f.exists() and json.loads(f.read_text())['job_id']==os.environ['SLURM_JOB_ID']:shutil.rmtree(p)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -u -m v74_gradient_balance.diagnose
