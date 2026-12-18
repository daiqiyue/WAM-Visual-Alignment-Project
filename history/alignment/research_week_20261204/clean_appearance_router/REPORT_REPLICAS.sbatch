#!/bin/bash
#SBATCH --job-name=cosmos-replica-summary
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=alignment/research_week_20261204/clean_appearance_router/replica-summary-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
root=alignment/research_week_20261204/clean_appearance_router
for order in 1 2; do
    if [ ! -s "$root/replica_evaluation/order_$order/expanded_results/analysis.json" ]; then
        phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.replica_evaluation final "$order"
    fi
done
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.replicated_panel_summary
