#!/bin/bash
#SBATCH --job-name=wam-cuda-probe
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=phase1/evidence/cuda-%j.log
set -uo pipefail
hostname
nvidia-smi -L
nvidia-smi --query-gpu=index,name,compute_mode --format=csv
phase1/envs/models/bin/python -u phase1/scripts/cuda_probe.py
env -u LD_LIBRARY_PATH -u LD_PRELOAD phase1/envs/models/bin/python -u phase1/scripts/cuda_probe.py
srun --ntasks=1 phase1/envs/models/bin/python -u phase1/scripts/cuda_probe.py
printf 'Probe allocated Slurm physical IDs explicitly\n'
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$SLURM_JOB_GPUS" phase1/envs/models/bin/python -u phase1/scripts/cuda_probe.py
printf 'Probe existing torch 2.6 environment without modifying it\n'
/path/to/home/scratch/conda/conda_env/mimic-video/bin/python -u phase1/scripts/cuda_probe.py
