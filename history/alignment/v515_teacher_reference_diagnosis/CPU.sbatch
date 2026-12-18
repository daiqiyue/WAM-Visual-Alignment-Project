#!/bin/bash
#SBATCH --job-name=cosmos-vjepa-reference-diagnosis
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v515_teacher_reference_diagnosis/cpu-%j.log
set -euo pipefail
sha256sum -c alignment/v515_teacher_reference_diagnosis/sources.sha256
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
exec phase1/envs/models/bin/python -B -u -m v515_teacher_reference_diagnosis.probe
