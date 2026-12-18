#!/bin/bash
#SBATCH --job-name=v182-joint-object-localization
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH --time=00:45:00
#SBATCH --output=alignment/v182_joint_object_localization/probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=2
phase1/envs/models/bin/python -B -u -m v182_joint_object_localization.probe
