#!/bin/bash
#SBATCH --job-name=v217-wrist-history-reliability
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v236_wrist_history_reliability/probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v236_wrist_history_reliability.probe run
