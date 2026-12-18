#!/bin/bash
#SBATCH --job-name=v135-noise-factor-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --output=alignment/v135_video_noise_factorization/verify-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
python3 -B -m v135_video_noise_factorization.verify
