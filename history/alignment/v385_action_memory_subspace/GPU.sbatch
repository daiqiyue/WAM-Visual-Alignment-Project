#!/bin/bash
#SBATCH --job-name=cosmos-joint-action-span
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --time-min=00:22:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v385_action_memory_subspace/gpu-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
exec phase1/envs/models/bin/python -B -u -m v385_action_memory_subspace.screen run
