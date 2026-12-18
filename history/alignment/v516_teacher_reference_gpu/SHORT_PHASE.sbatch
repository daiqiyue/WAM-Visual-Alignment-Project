#!/bin/bash
#SBATCH --job-name=cosmos-h100-clean-short-phase
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:08:00
#SBATCH --time-min=00:04:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v516_teacher_reference_gpu/short-phase-%j.log
set -euo pipefail
sha256sum -c alignment/v516_teacher_reference_gpu/short_phase_sources.sha256
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec phase1/envs/models/bin/python -B -u -m v516_teacher_reference_gpu.short_phase
