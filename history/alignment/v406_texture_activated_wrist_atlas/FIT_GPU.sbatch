#!/bin/bash
#SBATCH --job-name=cosmos-wrist-activation-fit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v406_texture_activated_wrist_atlas/fit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -c 'import torch; assert torch.cuda.is_available() and torch.ones(1,device="cuda").sum().item()==1'
exec phase1/envs/models/bin/python -B -u -m v406_texture_activated_wrist_atlas.calibrate
