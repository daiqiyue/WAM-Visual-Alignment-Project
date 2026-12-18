#!/bin/bash
#SBATCH --job-name=cosmos-second-object-reader
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=90G
#SBATCH --time=00:35:00
#SBATCH --time-min=00:17:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v373_second_object_reader/probe-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
exec phase1/envs/models/bin/python -B -u -m v373_second_object_reader.probe run
