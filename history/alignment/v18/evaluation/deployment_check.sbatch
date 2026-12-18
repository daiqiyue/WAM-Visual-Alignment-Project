#!/bin/bash
#SBATCH --job-name=v18-loss-head-removal-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --output=alignment/v18/jobs/deployment-check-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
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
python3 -u - <<'PY'
from v18.teacher_contract import allocation
from v18.evaluation.deployment_check import load_check
allocation();load_check();print('Deployment check allocation/source gates passed before Torch',flush=True)
PY
phase1/envs/models/bin/python -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -u -m v18.evaluation.deployment_check
