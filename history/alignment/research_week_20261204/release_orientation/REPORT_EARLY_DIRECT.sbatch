#!/bin/bash
#SBATCH --job-name=cosmos-early-receiver-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/research_week_20261204/release_orientation/early-report-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
dest="$PWD/alignment/research_week_20261204/release_orientation/early_direct_report_$SLURM_JOB_ID"
phase1/envs/models/bin/python -Bu -m research_week_20261204.release_orientation.early_receiver_report "$dest"
phase1/envs/models/bin/python -Bu - "$dest" <<'PY'
from pathlib import Path
import sys
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

out = Path(sys.argv[1])
root = out.parents[1]
checked = read(out/'verified.json')
files = {str(out/f):checked['hashes'][str(out/f)] for f in ('cases.csv','rollout_commands.npz')}
files[str(out/'verified.json')] = sha(out/'verified.json')
publish(root,files,'carry_and_placement_dec05',out.name+'_shared_receipt.json')
PY
