#!/bin/bash
#SBATCH --job-name=ap-research
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --constraint=gold6226
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:23:00
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/analysis-%j.log
set -euo pipefail
. /path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cpu.sh
umask 077
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME" MPLCONFIGDIR="$HOME"
root=/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215
function run_analysis() { phase1/envs/models/bin/python -Bu "$root/$1.py"; }
case "$1" in
 verify) run_analysis audit;run_analysis metric;run_analysis plots ;;
 paper) run_analysis manuscript; /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -Bu "$root/typeset.py";;
 replay) run_analysis replay ;;
 package) run_analysis archive ;;
 *) exit 32;;
esac
