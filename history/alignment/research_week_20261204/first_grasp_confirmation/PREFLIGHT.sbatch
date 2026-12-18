#!/bin/bash
#SBATCH --job-name=cosmos-first-grasp-confirm-reserve
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/first_grasp_confirmation/reserve-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
export cosmos_magick_lib="$MAGICK_HOME/lib64"
export python_bin="$PWD/phase1/envs/models/bin/python" module=research_week_20261204.first_grasp_confirmation.reserve
root="$PWD/alignment/research_week_20261204/first_grasp_confirmation"
export out="$root/qualification_CPU_$SLURM_JOB_ID"
mkdir "$out"
if [[ ! -f "$root/reservation.json" ]]; then
    "$python_bin" -Bu -m "$module" reserve
fi
prior=${1:-}
ids=()
for s in {0..4}; do
    if [[ -n "$prior" && -f "$prior/shard_$s/verified.json" ]]; then
        ln -s "$prior/shard_$s" "$out/shard_$s"
    else
        ids+=("$s")
    fi
done
if (( ${#ids[@]} )); then
    printf '%s\n' "${ids[@]}" | xargs -n 1 -P "$SLURM_CPUS_PER_TASK" bash -c \
        'LD_LIBRARY_PATH="$cosmos_magick_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$python_bin" -Bu -m "$module" qualify "$out" "$1" > "$out/part-$1.log" 2>&1' --
fi
"$python_bin" -Bu -m "$module" verify "$out"
