#!/bin/bash
#SBATCH --job-name=cosmos-fragment-remaining-budget
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=00:16:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/residual_goal_readout/remaining-budget-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
export py="$PWD/phase1/envs/models/bin/python" module=research_week_20261204.residual_goal_readout.entry_remaining_budget
export out="$PWD/alignment/research_week_20261204/residual_goal_readout/remaining_CPU_$SLURM_JOB_ID"
mkdir "$out"
seq 0 3 | xargs -n1 -P "$SLURM_CPUS_PER_TASK" bash -c 'exec "$py" -Bu -m "$module" step --root "$out" --shard "$1"' --
exec "$py" -Bu -m "$module" verify --root "$out"
