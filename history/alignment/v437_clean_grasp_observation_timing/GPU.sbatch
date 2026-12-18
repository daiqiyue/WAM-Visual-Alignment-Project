#!/bin/bash
#SBATCH --job-name=cosmos-grasp-observation-timing
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:48:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v437_clean_grasp_observation_timing/gpu-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
exec phase1/envs/models/bin/python -B -u -m v437_clean_grasp_observation_timing.probe run "$1"
