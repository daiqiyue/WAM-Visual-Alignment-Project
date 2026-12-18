#!/bin/bash
#SBATCH --job-name=ap-software
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=8
#SBATCH --mem=75G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/soft-%A_%a-%j.log
set -euo pipefail
. /path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cpu.sh
umask 077
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME"
export MUJOCO_GL=glx PYOPENGL_PLATFORM=glx LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=1
export PYTHONPATH="$a/current_contact:$a/receiver_alignment:$PYTHONPATH"
export MPLCONFIGDIR="$(mktemp -d)" 
command -v Xvfb
Xvfb -displayfd 3 -screen 0 800x600x24 +extension GLX -nolisten tcp 3>"$HOME/display" &
display_proc=$!
trap 'kill "$display_proc" 2>/dev/null || true' EXIT
for i in {1..80}; do if test -s "$HOME/display";then break;fi;sleep .1;done
export DISPLAY=:$(cat "$HOME/display")
kill -0 "$display_proc"
phase1/envs/models/bin/python -Bu "/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/draw.py" "$@"
