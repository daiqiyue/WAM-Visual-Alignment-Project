#!/bin/bash
#SBATCH --job-name=cosmos-clean-terminal-poses
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/placement_pose_retrieval/terminal-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
base=alignment/research_week_20261204/placement_pose_retrieval
out="$PWD/$base/terminal_CPU_$SLURM_JOB_ID"
mkdir "$out"
pids=()
for task in {0..9}; do
    phase1/envs/models/bin/python -Bu -m research_week_20261204.placement_pose_retrieval.terminal_labels run "$out" "$task" > "$out/part-$task.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
phase1/envs/models/bin/python -Bu -m research_week_20261204.placement_pose_retrieval.terminal_labels report "$out"
