#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --job-name=ol-timing
#SBATCH --constraint=gold6226
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --open-mode=append
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215/log-%j.txt
set -euo pipefail
. /path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cpu.sh
umask 077
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME" MPLCONFIGDIR="$HOME"
g="/path/to/Conv_AI/alignment/research_week_20261204/terminal_guidance_20261215"
export PYTHONPATH="$g:/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215:/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215:/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named:$PYTHONPATH"
phase1/envs/models/bin/python -Bu "$g/$1.py" "${@:2}"
