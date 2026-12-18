#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v228_action_metric_depth.qualify probe
