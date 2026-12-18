#!/bin/bash
#SBATCH --job-name=wam-prepare
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=phase1/evidence/prepare-%j.log
set -uo pipefail
test -n "${SLURM_JOB_ID:-}" || exit 1
hostname
date -u
python -u phase1/scripts/prepare_assets.py --download > phase1/evidence/download_resume.log 2>&1 &
asset_pid=$!
sh phase1/scripts/setup_env.sh > phase1/evidence/setup_env_retry.log 2>&1
env_status=$?
wait "$asset_pid"
asset_status=$?
printf 'environment_exit=%s assets_exit=%s\n' "$env_status" "$asset_status"
test "$env_status" -eq 0 && test "$asset_status" -eq 0
