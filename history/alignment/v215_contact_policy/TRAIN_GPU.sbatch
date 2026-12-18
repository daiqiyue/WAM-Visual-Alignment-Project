#!/bin/bash
#SBATCH --job-name=v215-contact-policy-paired
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --array=0-1%2
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=01:28:00
#SBATCH --output=alignment/v215_contact_policy/train-%A_%a.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v215_contact_policy.experiment
