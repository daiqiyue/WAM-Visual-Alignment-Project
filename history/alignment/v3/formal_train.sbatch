#!/bin/bash
#SBATCH --job-name=v3-formal-training
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node
#SBATCH --output=alignment/v3/evidence/job-%j.log
set -euo pipefail
ulimit -c 0
mode="$1"
seed="$2"
target="$3"
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -u -c 'from stage_robot import stage_robot; stage_robot()'
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
args=(--mode "$mode" --seed "$seed" --updates "$target" --weight 0.1)
latest="alignment/v3/outputs/formal_training/$mode/seed$seed/latest.pt"
if [ -f "$latest" ]; then args+=(--resume "$latest"); fi
if [ "$mode" = svam_cosmos ]; then
 decoder="alignment/v3/outputs/distillation/seed$seed/selected.pt"
 python3 - "$seed" <<'PY'
import json,sys,hashlib
from pathlib import Path
p=Path('alignment/v3/outputs/distillation')/('seed'+sys.argv[1]);assert json.loads((p/'status.json').read_text())['heldout_improved'];lock=json.loads((p/'selection_lock.json').read_text());assert hashlib.sha256((p/'selected.pt').read_bytes()).hexdigest()==lock['sha256'];assert int(sys.argv[1])==0 or lock['formal_distillation_seed']==int(sys.argv[1])
PY
 args+=(--decoupler "$decoder")
fi
if [[ "$mode" == svam_* ]]; then
 phase1/envs/models/bin/python -u -m v3.formal_svam_train "${args[@]}"
else
 phase1/envs/models/bin/python -u -m v3.formal_train "${args[@]}"
fi
if [ "$target" -lt 5000 ]; then
 if [ "$target" -eq 1000 ]; then next=2500; limit=00:45:00; else next=5000; limit=01:15:00; fi
 next_job=$(sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" --time="$limit" --job-name="v3-formal-$mode-s$seed" alignment/v3/formal_train.sbatch "$mode" "$seed" "$next")
 python3 - "$mode" "$seed" "$target" "$next" "$next_job" <<'PY'
import json,sys,os
from pathlib import Path
with Path('alignment/v3/evidence/formal_staged_jobs.jsonl').open('a') as out:out.write(json.dumps({'mode':sys.argv[1],'seed':int(sys.argv[2]),'completed_stage':int(sys.argv[3]),'next_target':int(sys.argv[4]),'job_id':sys.argv[5],'parent_job':os.environ['SLURM_JOB_ID'],'total_planned_updates':5000})+'\n')
PY
fi
