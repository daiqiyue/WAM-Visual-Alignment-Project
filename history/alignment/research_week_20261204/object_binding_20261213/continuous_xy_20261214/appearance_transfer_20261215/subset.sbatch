#!/bin/bash
#SBATCH --job-name=ap-run
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=24
#SBATCH --mem=78G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/pairs-%A_%a-%j.log
set -euo pipefail
. /path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cpu.sh
umask 077
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME"
phase1/envs/models/bin/python -Bu "/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/control_checks.py"
