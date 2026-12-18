#!/bin/bash
#SBATCH --job-name=v205-dense-motion-attention
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=01:15:00
#SBATCH --output=alignment/v205_dense_motion_attention/train-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v205_dense_motion_attention.restore_recovery
