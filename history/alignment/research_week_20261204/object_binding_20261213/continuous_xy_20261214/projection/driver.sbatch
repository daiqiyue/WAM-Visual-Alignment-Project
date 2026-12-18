#!/bin/bash
#SBATCH --job-name=xy-proj
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:28:00
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/projection/log-%A_%a-%j.log
set -euo pipefail
. /path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cpu.sh
umask 077
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME"
xy="$PWD/$base/continuous_xy_20261214"
export PYTHONPATH="$xy:$PYTHONPATH"
case "$1" in
 freeze) phase1/envs/models/bin/python -Bu "$xy/projection/freeze.py" run ;;
 worker) phase1/envs/models/bin/python -Bu "$xy/projection/worker.py" ;;
 assess) phase1/envs/models/bin/python -Bu "$xy/projection/assess.py" ;;
 *) exit 22 ;;
esac
