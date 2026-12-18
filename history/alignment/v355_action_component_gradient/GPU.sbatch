#!/bin/bash
#SBATCH --job-name=visual-align-action-axis
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v355_action_component_gradient/gpu-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v355_action_component_gradient.probe run
