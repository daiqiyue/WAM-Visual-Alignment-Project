#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=alignment/v217_visual_proprio_reliability/probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=2
phase1/envs/models/bin/python -B -u -m v217_visual_proprio_reliability.probe
