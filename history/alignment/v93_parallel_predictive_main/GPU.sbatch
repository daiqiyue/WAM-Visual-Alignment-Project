#!/bin/bash
#SBATCH --job-name=v93-clean-native-predictive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v93_parallel_predictive_main/GPU-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python - <<'PY'
import json,os,torch
from pathlib import Path
assert torch.cuda.is_available()
assert float(torch.ones(32,device='cuda').sum())==32
torch.cuda.synchronize()
p=Path('alignment/v93_parallel_predictive_main')/('GPU_availability_'+os.environ['SLURM_JOB_ID']+'.json')
p.write_text(json.dumps(dict(status='passed',job=os.environ['SLURM_JOB_ID'],GPU=torch.cuda.get_device_name(),node=os.environ['SLURMD_NODENAME'],CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),SLURM_JOB_GPUS=os.environ.get('SLURM_JOB_GPUS')),indent=2)+'\n')
PY
cleanup_staging() {
python3 - <<'PY'
import json,os,shutil
from pathlib import Path
p=Path('/tmp')/f"researcher_cosmos_{os.environ['SLURM_JOB_ID']}"
proof=p/'robot/verified_C0.json'
if proof.exists() and json.loads(proof.read_text())['job_id']==os.environ['SLURM_JOB_ID']:
    shutil.rmtree(p)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -u -m v93_parallel_predictive_main.train --arm "$1"
