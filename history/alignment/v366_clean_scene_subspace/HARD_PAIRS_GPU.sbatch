#!/bin/bash
#SBATCH --job-name=cosmos-clean-scene-subspace
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=88G
#SBATCH --time=00:28:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v366_clean_scene_subspace/hard-pairs-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
phase1/envs/models/bin/python -B -u -m v366_clean_scene_subspace.hard_pairs extract
