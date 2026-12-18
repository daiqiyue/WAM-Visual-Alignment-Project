#!/bin/bash
#SBATCH --job-name=plus-long-rgb-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/expanded_plus/audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "$1" == lock ]]; then
    phase1/envs/models/bin/python -B -u -m expanded_plus.protocol
else
    phase1/envs/models/bin/python -B -u -m expanded_plus.aggregate "$@"
fi
