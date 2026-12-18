#!/bin/bash
#SBATCH --job-name=cosmos-directional-sensor-probe
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:24:00
#SBATCH --time-min=00:14:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v390_directional_camera_attention/sensor-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v390_directional_camera_attention.sensor_probe run "$1"
