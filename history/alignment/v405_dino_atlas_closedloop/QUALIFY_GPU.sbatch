#!/bin/bash
#SBATCH --job-name=cosmos-dino-atlas-clean-fitcheck
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:35:00
#SBATCH --time-min=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v405_dino_atlas_closedloop/qualification-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v405_dino_atlas_closedloop.evaluate qualification
