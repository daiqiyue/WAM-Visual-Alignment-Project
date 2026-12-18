#!/bin/bash
#SBATCH --job-name=cosmos-clean-stage-labels
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/phase-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
base=alignment/research_week_20261204/object_binding_20261213/contact_deadline
pids=()
for t in 0 1; do
    phase1/envs/models/bin/python -Bu "$base/clean_phase_recovery.py" --plan "$base/clean_phase_recovery_lock.json" --task "$t" --out "$base/phase_${SLURM_JOB_ID}_$t.json" > "$base/phase_${SLURM_JOB_ID}_$t.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi
phase1/envs/models/bin/python -Bu "$base/clean_phase_recovery.py" --report "$SLURM_JOB_ID"
