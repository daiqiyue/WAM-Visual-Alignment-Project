#!/bin/bash
#SBATCH --job-name=v217-grip-surface-readout
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v237_grip_relative_surface/probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v237_grip_relative_surface.probe
