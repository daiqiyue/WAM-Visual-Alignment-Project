#!/bin/bash
#SBATCH --job-name=v8-gradient-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --output=alignment/v8/evidence/job-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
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
python3 - <<'PY'
import json
from pathlib import Path
base=Path('alignment/v6')
assert json.loads((base/'evidence/cpu_tests.json').read_text())['passed']
assert json.loads((base/'evidence/theia_cpu_loading.json').read_text())['strict_encoder_restore']
assert json.loads((base/'evidence/storage_migration_summary.json').read_text())['status']=='completed'
assert (base/'storage.json').exists()
PY
python3 - <<'CPU'
import json
from pathlib import Path
assert json.loads(Path('alignment/v8/evidence/cpu_checks.json').read_text())['passed']
CPU
phase1/envs/models/bin/python -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -u -m v8.gradient_diagnostic

