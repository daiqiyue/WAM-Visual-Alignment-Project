#!/bin/bash
#SBATCH --job-name=v8-pilot-gate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v8/evidence/pilot-gate-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1
phase1/envs/models/bin/python - <<'CHECK'
from v8.pilot import gate
plan=gate()
print('actual smoke, source identity, restore and measured cost gates passed',plan['identity_sha256'])
CHECK
