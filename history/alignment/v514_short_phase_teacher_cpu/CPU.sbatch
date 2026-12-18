#!/bin/bash
#SBATCH --job-name=cosmos-vjepa-clean-phase-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --time-min=00:17:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v514_short_phase_teacher_cpu/cpu-%j.log
set -euo pipefail
gpu=7257943
state=$(squeue -h -j "$gpu" -o '%T %R')
if [[ "$state" != 'PENDING (Priority)' && "$state" != 'PENDING (Resources)' && "$state" != 'PENDING (None)' ]]; then
    printf 'Original V100 no longer waiting: %s\n' "$state"
    exit 0
fi
sha256sum -c alignment/v514_short_phase_teacher_cpu/sources.sha256
scontrol hold "$gpu"
if [[ $(squeue -h -j "$gpu" -o '%T %R') != 'PENDING (JobHeldUser)' ]]; then
    exit 0
fi
fallback_exit() {
    if [[ ! -s alignment/v514_short_phase_teacher_cpu/verified.json ]]; then
        if [[ $(squeue -h -j "$gpu" -o '%T %R') == 'PENDING (JobHeldUser)' ]]; then
            scontrol release "$gpu"
        fi
    fi
}
trap fallback_exit EXIT
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -B -u -m v514_short_phase_teacher_cpu.probe
