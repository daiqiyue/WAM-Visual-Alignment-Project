#!/bin/bash
#SBATCH --job-name=cosmos-registered-handoff-physics
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=5
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/registered_continuation/physics-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
export module=research_week_20261204.registered_continuation.handoff_physics
export py="$PWD/phase1/envs/models/bin/python"
export out="$PWD/alignment/research_week_20261204/registered_continuation/physics_CPU_$SLURM_JOB_ID"
test -e alignment/research_week_20261204/registered_continuation/physics_lock.json || "$py" -Bu -m "$module" freeze
mkdir "$out"
seq 0 4 | xargs -n1 -P "$SLURM_CPUS_PER_TASK" bash -c 'exec "$py" -Bu -m "$module" replay --root "$out" --worker "$1"' --
exec "$py" -Bu -m "$module" report --root "$out"
