#!/bin/bash
#SBATCH --job-name=wam-video-preview
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=phase1/evidence/preview-%j.log
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export LIBERO_CONFIG_PATH="$PWD/phase1/configs/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python phase1/scripts/run_diagnostic.py --model lightwam --stage preview --mode prediction
first_status=$?
phase1/envs/models/bin/python phase1/scripts/run_diagnostic.py --model dit4dit --stage preview --mode prediction
second_status=$?
phase1/envs/models/bin/python phase1/scripts/make_previews.py
python phase1/scripts/report.py
test "$first_status" -eq 0 && test "$second_status" -eq 0
