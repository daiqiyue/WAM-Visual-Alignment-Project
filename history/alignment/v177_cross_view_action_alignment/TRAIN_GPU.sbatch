#!/bin/bash
#SBATCH --job-name=v177-physical-cross-view-10000
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --exclude=compute-node,compute-node
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v177_cross_view_action_alignment/train-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v177_cross_view_action_alignment.production --train
