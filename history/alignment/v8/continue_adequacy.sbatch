#!/bin/bash
#SBATCH --job-name=v8-adequacy5000
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:15:00
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --output=alignment/v8/evidence/adequacy-%j.log
set -euo pipefail
ulimit -c 0
phase="${1:?Pass smoke or full; smoke also requires --time=00:10:00 at submission}"
case "$phase" in smoke|full) ;; *) exit 2 ;; esac
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 - "$phase" <<'CPU'
import sys
from v8.continue_adequacy import gate, check_allocation
plan = gate(sys.argv[1])
check_allocation(plan, sys.argv[1])
print('Selected continuation plan:', plan['identity_sha256'])
CPU
cleanup_staging() {
  python3 - <<'PY'
import json,os,shutil
from pathlib import Path
job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
directory=Path('/tmp')/f'researcher_cosmos_{job}'
proof=directory/'robot/verified_C0.json'
if proof.exists():
    assert json.loads(proof.read_text())['job_id']==job
    shutil.rmtree(directory)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -u -m v8.continue_adequacy --phase "$phase"
