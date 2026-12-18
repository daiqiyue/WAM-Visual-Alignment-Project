#!/bin/bash
#SBATCH --job-name=v148-clean-wrist-relation
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --exclude=compute-node,compute-node
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v148_current_wrist_structure/probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
phase1/envs/models/bin/python -B -u -m v148_current_wrist_structure.probe
