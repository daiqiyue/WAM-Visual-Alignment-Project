#!/bin/bash
#SBATCH --job-name=v25-decay-CPU-evidence
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v25/decay1x/analysis/jobs/evidence-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
if [ "$V25_ANALYSIS" = curves ]; then
 phase1/envs/models/bin/python -u -m v25.decay1x.analysis.curves --label "final5000_CPU_${SLURM_JOB_ID}"
elif [ "$V25_ANALYSIS" = videos ]; then
 phase1/envs/models/bin/python -u -m v25.decay1x.analysis.videos
elif [ "$V25_ANALYSIS" = dispatch ]; then
 phase1/envs/models/bin/python -u -m v25.decay1x.analysis.dispatch
else
 exit 2
fi
