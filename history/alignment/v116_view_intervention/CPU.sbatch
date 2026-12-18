#!/bin/bash
#SBATCH --job-name=v116-view-intervention-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/v116_view_intervention/cpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$1" in
    lock) phase1/envs/models/bin/python -B -u -m v116_view_intervention.common ;;
    summary) phase1/envs/models/bin/python -B -u -m v116_view_intervention.audit "$2" ;;
    *) exit 2 ;;
esac
