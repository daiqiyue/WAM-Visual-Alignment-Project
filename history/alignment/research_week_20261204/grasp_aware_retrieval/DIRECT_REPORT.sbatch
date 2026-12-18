#!/bin/bash
#SBATCH --job-name=cosmos-relation-summary
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_aware_retrieval/direct-report-%j.log
set -eu
export PYTHONPATH="$PWD/alignment" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m research_week_20261204.grasp_aware_retrieval.direct_report "$1"
python3 -B -m research_week_20261204.grasp_aware_retrieval.archive_direct
