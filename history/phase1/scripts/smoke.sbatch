#!/bin/bash
#SBATCH --job-name=wam-smoke
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=phase1/evidence/smoke-%j.log
set -uo pipefail
test -n "${SLURM_JOB_ID:-}" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export LIBERO_CONFIG_PATH="$PWD/phase1/configs/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Finish small CPU dependencies and materialize frozen inputs in the allocation.
# All model execution below remains inside this one-GPU job.
if ! test -f phase1/cases.jsonl || ! test -f phase1/configs/libero/config.yaml; then
  bash phase1/scripts/finish_prepare.sbatch || exit 1
fi
phase1/envs/models/bin/python phase1/scripts/run_diagnostic.py --model lightwam
lightwam_exit=$?
phase1/envs/models/bin/python phase1/scripts/run_diagnostic.py --model dit4dit
dit4dit_exit=$?
printf 'lightwam_exit=%s dit4dit_exit=%s\n' "$lightwam_exit" "$dit4dit_exit"
test "$lightwam_exit" -eq 0 && test "$dit4dit_exit" -eq 0
