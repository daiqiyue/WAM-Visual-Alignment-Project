#!/bin/bash
#SBATCH --job-name=v186-action-attention-grounding
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=75G
#SBATCH --time=00:40:00
#SBATCH --output=alignment/v186_action_attention_grounding/probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v186_action_attention_grounding.probe
