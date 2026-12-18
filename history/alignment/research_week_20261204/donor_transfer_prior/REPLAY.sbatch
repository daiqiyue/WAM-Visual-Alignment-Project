#!/bin/bash
#SBATCH --job-name=cosmos-donor-prior-replay
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=36G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/donor_transfer_prior/replay-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
base="$PWD/alignment/research_week_20261204/donor_transfer_prior"
out="$base/replay_$SLURM_JOB_ID"
mkdir "$out"
module=research_week_20261204.donor_transfer_prior.replay_disagreement
mapfile -t tasks < <(phase1/envs/models/bin/python -Bu -m "$module" tasks)
test "${#tasks[@]}" -gt 0
pids=()
for t in "${tasks[@]}"; do
    phase1/envs/models/bin/python -Bu -m "$module" "$t" "$out" > "$out/part-$t.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
phase1/envs/models/bin/python -Bu -m "$module" summarize "$out"
