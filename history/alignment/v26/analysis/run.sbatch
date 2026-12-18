#!/bin/bash
#SBATCH --job-name=v26-covariance-CPU-evidence
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v26/analysis/jobs/evidence-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
if [ "$V26_ANALYSIS" = curves ]; then
 phase1/envs/models/bin/python -u -m v26.analysis.curves --label "final5000_CPU_${SLURM_JOB_ID}"
elif [ "$V26_ANALYSIS" = videos ]; then
 phase1/envs/models/bin/python -u -m v26.analysis.videos
elif [ "$V26_ANALYSIS" = dispatch ]; then
 phase1/envs/models/bin/python -u -m v26.analysis.dispatch
else
 exit 2
fi
