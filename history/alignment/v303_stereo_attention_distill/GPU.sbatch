#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-stereo-attention-distill
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --array=0-1
#SBATCH --no-requeue
#SBATCH --output=alignment/v303_stereo_attention_distill/train-%A_%a.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v303_stereo_attention_distill.train run "$SLURM_ARRAY_TASK_ID"
