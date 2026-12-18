#!/bin/bash
#SBATCH --job-name=cosmos-arbitration-shadow
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/scene_retrieval_alignment/arbitration-report-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
folder="$PWD/alignment/research_week_20261204/scene_retrieval_alignment"
input="$folder/arbitration_calibration_$1/verified.json"
out="$folder/arbitration_shadow_$SLURM_JOB_ID.json"
phase1/envs/models/bin/python -Bu -m research_week_20261204.scene_retrieval_alignment.arbitration_shadow "$input" "$out"
phase1/envs/models/bin/python -Bu - "$input" "$out" <<'PY'
from pathlib import Path
import sys
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import HERE, sha

files = {str(Path(argument)):sha(Path(argument)) for argument in sys.argv[1:]}
publish(HERE,files,'scene_arbitration_dec05',Path(sys.argv[2]).stem+'_shared_receipt.json')
PY
