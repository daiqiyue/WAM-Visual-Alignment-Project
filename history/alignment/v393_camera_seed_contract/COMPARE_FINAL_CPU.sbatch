#!/bin/bash
#SBATCH --job-name=cosmos-camera-final-compare
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v393_camera_seed_contract/final-compare-%j.log
set -euo pipefail
base=alignment/v393_camera_seed_contract
exec phase1/envs/models/bin/python -B -u "$base/compare_audited.py" --require-complete \
    "$base/verified_full_development_${SLURM_JOB_ID}.json" \
    "$base/external_to_current_wrist/verified_closedloop_$1.json" \
    "$base/static_external_keys/verified_closedloop_$2.json" \
    "$base/calibrated_video_links/verified_closedloop_$3.json"
