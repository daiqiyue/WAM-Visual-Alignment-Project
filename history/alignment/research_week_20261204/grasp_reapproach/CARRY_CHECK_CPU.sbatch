#!/bin/bash
#SBATCH --job-name=cosmos-expected-carry-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_reapproach/carry-check-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
work="$PWD/alignment/research_week_20261204/grasp_reapproach"
module=research_week_20261204.grasp_reapproach.carry_check
case "$1" in
    calibrate)
        exec phase1/envs/models/bin/python -Bu -m "$module" calibrate --path "$work/carry_fit_CPU_$SLURM_JOB_ID";;
    shadow)
        task=${SLURM_ARRAY_TASK_ID:-$2}
        exec phase1/envs/models/bin/python -Bu -m "$module" shadow --task "$task" --path "$work/carry_shadow_${task}_CPU_$SLURM_JOB_ID";;
    *)
        exec phase1/envs/models/bin/python -Bu -m "$module" "$@";;
esac
