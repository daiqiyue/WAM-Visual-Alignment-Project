#!/bin/bash
#SBATCH --job-name=cosmos-depth-action-probe
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:35:00
#SBATCH --time-min=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v424_depth_action_qualification/gpu-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
phase1/envs/models/bin/python -B -u -m v424_depth_action_qualification.probe run
