#!/bin/bash
#SBATCH --job-name=v188-inference-grounded-policy-restore-10000
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --exclude=compute-node,compute-node
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v188_inference_grounded_policy/train-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v188_inference_grounded_policy.checkpoint_recovery train
