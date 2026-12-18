#!/bin/bash
#SBATCH --job-name=v175-shifted-motion-readout
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=70G
#SBATCH --exclude=compute-node,compute-node
#SBATCH --time=00:30:00
#SBATCH --output=alignment/v175_shifted_clean_registration/expanded-probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v175_shifted_clean_registration.expanded gpu
