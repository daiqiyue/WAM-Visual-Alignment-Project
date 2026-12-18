#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-work-readers
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --constraint=L40S
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v217_visual_proprio_reliability/static_context/multi_reader/screen-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v217_visual_proprio_reliability.static_work_surface_multi_reader
