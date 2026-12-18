#!/bin/bash
#SBATCH --job-name=v115-replan-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=alignment/v115_replan4/cpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "$1" == lock ]]; then
    phase1/envs/models/bin/python -B -u -m v115_replan4.common
else
    [[ "$1" == summary ]]
    phase1/envs/models/bin/python -B -u -m v115_replan4.audit
fi
