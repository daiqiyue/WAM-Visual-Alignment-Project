#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-frozen-wrist-mix
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:26:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v326_native_wrist_checkpoint_mix/gpu-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v326_native_wrist_checkpoint_mix.mix run
