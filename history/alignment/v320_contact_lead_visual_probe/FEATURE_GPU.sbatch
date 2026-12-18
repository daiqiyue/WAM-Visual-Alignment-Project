#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-fixture-raw-contact-probe
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v320_contact_lead_visual_probe/feature-%A_%a.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v320_contact_lead_visual_probe.probe extract "$SLURM_ARRAY_TASK_ID" "$1"
