#!/bin/bash
#SBATCH --job-name=v147-matched-wrist-memory-region-probe
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v147_wrist_memory_regions/probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
phase1/envs/models/bin/python -B -u -m v147_wrist_memory_regions.probe
