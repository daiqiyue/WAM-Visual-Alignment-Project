#!/bin/bash
#SBATCH --job-name=v25-3x-CPU-evidence
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v25/strength3x/analysis/report_revision1/jobs/evidence-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
if [ "$V25_ANALYSIS" = curves ]; then
 phase1/envs/models/bin/python -u -m v25.strength3x.analysis.report_revision1.curves --label "final5000_CPU_${SLURM_JOB_ID}"
elif [ "$V25_ANALYSIS" = videos ]; then
 phase1/envs/models/bin/python -u -m v25.strength3x.evaluation.coefficient_pair
 phase1/envs/models/bin/python -u -m v25.strength3x.analysis.videos
else
 exit 2
fi
