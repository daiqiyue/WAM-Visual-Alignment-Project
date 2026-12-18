#!/bin/bash
#SBATCH --job-name=v154-wrist-metric-compare
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v154_wrist_metric_correspondence/qualify-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
phase1/envs/models/bin/python -B -u -m v154_wrist_metric_correspondence.qualify
