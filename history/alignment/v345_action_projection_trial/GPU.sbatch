#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-action-projection-750
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v345_action_projection_trial/gpu-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v345_action_projection_trial.experiment "$@"
