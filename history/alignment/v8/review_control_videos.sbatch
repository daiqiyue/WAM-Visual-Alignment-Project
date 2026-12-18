#!/bin/bash
#SBATCH --job-name=v8-control-video-review
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/v8/evidence/control-video-review-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export MPLCONFIGDIR="/tmp/researcher_v8_video_mpl_${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/researcher_v8_video_cache_${SLURM_JOB_ID}"
phase1/envs/models/bin/python -u -m v8.review_control_videos
