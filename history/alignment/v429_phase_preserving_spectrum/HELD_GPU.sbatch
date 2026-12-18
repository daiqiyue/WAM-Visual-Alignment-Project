#!/bin/bash
#SBATCH --job-name=cosmos-spectrum-held-actions
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:32:00
#SBATCH --time-min=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v429_phase_preserving_spectrum/held-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v429_phase_preserving_spectrum.held_actions run
