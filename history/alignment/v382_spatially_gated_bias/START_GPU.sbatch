#!/bin/bash
#SBATCH --job-name=cosmos-spatial-gate-start
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH --time-min=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v382_spatially_gated_bias/first-action-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
phase1/envs/models/bin/python -B -u -m v382_spatially_gated_bias.replay_starts run
