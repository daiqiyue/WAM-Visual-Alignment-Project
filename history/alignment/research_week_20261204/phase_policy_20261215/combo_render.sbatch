#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --job-name=ol-mean
#SBATCH --constraint=gold6226
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --open-mode=append
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215/log-%j.txt
set -euo pipefail
. /path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp/cpu.sh
umask 077
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME" MPLCONFIGDIR="$HOME"
g="/path/to/Conv_AI/alignment/research_week_20261204/phase_policy_20261215"
export PYTHONPATH="$g:/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215:/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named:$PYTHONPATH"
export PYTHONPATH="$a/current_contact:$a/receiver_alignment:$PYTHONPATH"
export MUJOCO_GL=glx PYOPENGL_PLATFORM=glx LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=1
Xvfb -displayfd 3 -screen 0 800x600x24 +extension GLX -nolisten tcp 3>"$HOME/display" &
display_proc=$!
trap 'kill "$display_proc" 2>/dev/null || true' EXIT
for i in {1..80}; do if test -s "$HOME/display";then break;fi;sleep .1;done
export DISPLAY=:$(cat "$HOME/display")
kill -0 "$display_proc"
phase1/envs/models/bin/python -Bu "$g/combo_frames.py" "$@"
