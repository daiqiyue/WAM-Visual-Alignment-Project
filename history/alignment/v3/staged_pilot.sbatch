#!/bin/bash
#SBATCH --job-name=v3-staged-pilot
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node
#SBATCH --output=alignment/v3/evidence/job-%j.log
set -euo pipefail
ulimit -c 0
mode="$1"
target="$2"
weight="${3:-0.1}"
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -u -c 'from stage_robot import stage_robot; stage_robot()'
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
args=(--mode "$mode" --updates "$target" --weight "$weight")
latest="alignment/v3/outputs/pilot/$mode/seed0/latest.pt"
if [ -f "$latest" ]; then args+=(--resume "$latest"); fi
if [ "$mode" = svam_cosmos ]; then args+=(--decoupler alignment/v3/outputs/distillation/seed0/selected.pt); fi
if [[ "$mode" == svam_* ]]; then
 phase1/envs/models/bin/python -u -m v3.svam_entry train "${args[@]}"
else
 phase1/envs/models/bin/python -u -m v3.train "${args[@]}"
fi
if [ "$target" -lt 5000 ]; then
 if [ "$target" -eq 1000 ]; then next=2500; limit=00:45:00; else next=5000; limit=01:15:00; fi
 if [ "$mode" = frozen_video_baseline ]; then
  if [ "$target" -eq 1000 ]; then limit=00:35:00; else limit=00:45:00; fi
 fi
 next_job=$(sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" --time="$limit" --job-name="v3-next-$mode" alignment/v3/staged_pilot.sbatch "$mode" "$next" "$weight")
 python3 - "$mode" "$target" "$next" "$next_job" <<'PY'
import json,sys,os
from pathlib import Path
with Path('alignment/v3/evidence/staged_jobs.jsonl').open('a') as out:out.write(json.dumps({'mode':sys.argv[1],'completed_stage':int(sys.argv[2]),'next_target':int(sys.argv[3]),'job_id':sys.argv[4],'parent_job':os.environ['SLURM_JOB_ID'],'total_planned_updates':5000})+'\n')
PY
fi
