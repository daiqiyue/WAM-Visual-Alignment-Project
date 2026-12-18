#!/bin/bash
#SBATCH --job-name=cosmos-placement-outcome-replay
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/relative_placement_alignment/outcome-replay-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
export python_bin="$PWD/phase1/envs/models/bin/python" module=research_week_20261204.relative_placement_alignment.outcome_replay job="$1"
base="$PWD/alignment/research_week_20261204/relative_placement_alignment"
out="$base/replay_CPU_$SLURM_JOB_ID"
export out
mkdir "$out"
"$python_bin" -Bu -m "$module" freeze "$job"
seq 0 3 | xargs -n 1 -P "$SLURM_CPUS_PER_TASK" bash -c +    '"$python_bin" -Bu -m "$module" run "$job" "$out/shard_$1" "$1" > "$out/part-$1.log" 2>&1' _
"$python_bin" -Bu -m "$module" report "$job" "$out"
