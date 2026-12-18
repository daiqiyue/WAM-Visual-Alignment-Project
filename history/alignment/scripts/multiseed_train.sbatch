#!/bin/bash
#SBATCH --job-name=cosmos-multiseed
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=alignment/evidence/multiseed-%j.log
set -euo pipefail
mode="$1"
seed="$2"
python3 - <<'PY'
import json
from pathlib import Path
for mode in ['continued_baseline','frozen_video_baseline','svam_cosmos','svam_structure_control','robustwam_cosmos','agra_cosmos']:
    p=Path('alignment/outputs')/mode/'seed0/v2_pilot1000/status.json'
    s=json.loads(p.read_text())
    assert s['status']=='completed' and s.get('updates_completed',s.get('action_updates'))==1000,(mode,s['status'])
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/alignment/scripts${PYTHONPATH:+:$PYTHONPATH}"
phase1/envs/models/bin/python -u -c 'from stage_robot import stage_robot; stage_robot()'
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
for updates in 100 1000; do
  if [ "$updates" -eq 100 ]; then label=v2_optimization100; else label=v2_pilot1000; fi
  common=(--seed "$seed" --run-label "$label")
  resume=()
  if [ "$updates" -eq 1000 ]; then resume=(--resume "alignment/outputs/$mode/seed$seed/v2_optimization100/latest.pt"); fi
  case "$mode" in
    continued_baseline|frozen_video_baseline)
      phase1/envs/models/bin/python -u alignment/scripts/train_baseline.py --mode "$mode" --updates "$updates" --action-update lora --learning-rate 1e-5 "${common[@]}" "${resume[@]}" ;;
    svam_cosmos|svam_structure_control)
      distill=100
      dec=()
      if [ "$updates" -eq 1000 ]; then
        distill=0
        dec=(--decoupler-checkpoint "alignment/outputs/$mode/seed$seed/v2_optimization100/decouplers.pt")
      fi
      phase1/envs/models/bin/python -u alignment/scripts/train_svam.py --mode "$mode" --distill-updates "$distill" --action-updates "$updates" --action-update lora --learning-rate 1e-5 "${common[@]}" "${resume[@]}" "${dec[@]}" ;;
    robustwam_cosmos)
      phase1/envs/models/bin/python -u alignment/scripts/train_robustwam.py --updates "$updates" "${common[@]}" "${resume[@]}" ;;
    agra_cosmos)
      phase1/envs/models/bin/python -u alignment/scripts/train_agra.py --updates "$updates" "${common[@]}" "${resume[@]}" ;;
    *) exit 64 ;;
  esac
done
