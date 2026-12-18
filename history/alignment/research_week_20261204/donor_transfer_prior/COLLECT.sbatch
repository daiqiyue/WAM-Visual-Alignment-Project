#!/bin/bash
#SBATCH --job-name=cosmos-donor-union
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=42G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/donor_transfer_prior/collect-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
base="$PWD/alignment/research_week_20261204/donor_transfer_prior"
split="$1"
out="$base/${split}_$SLURM_JOB_ID"
mkdir "$out"
pids=()
if [[ "$split" == smoke ]]; then
    for scope in train validation; do
        mkdir "$out/$scope"
        phase1/envs/models/bin/python -Bu -m research_week_20261204.donor_transfer_prior.collect 8 "$scope" "$out/$scope" 4 > "$out/$scope.log" 2>&1 &
        pids+=("$!")
    done
else
    for t in {0..9}; do
        phase1/envs/models/bin/python -Bu -m research_week_20261204.donor_transfer_prior.collect "$t" "$split" "$out" > "$out/part-$t.log" 2>&1 &
        pids+=("$!")
    done
fi
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
test "$failed" -eq 0
