#!/bin/bash
#SBATCH --job-name=ap-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=00:19:00
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/analysis-%j.log
set -euo pipefail
. /path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cpu.sh
umask 077
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME"
export MPLBACKEND=Agg
xy="$PWD/$base/continuous_xy_20261214/appearance_transfer_20261215"
case "$1" in
 preflight|prepare) phase1/envs/models/bin/python -Bu "$xy/routes.py" "$1" ;;
 replay|visual|statistics_new|verify_pair|score|audit|reserve|review|plots|validation|evidence|geometry|checks|test|reproduce|archive|analyze|compare|verify|accuracy|inspect|encoder|power|summary|mechanism|assay)
   phase1/envs/models/bin/python -Bu "$xy/$1.py" ;;
 paper) /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -Bu "$xy/typeset.py" ;;
 *) exit 25 ;;
esac
