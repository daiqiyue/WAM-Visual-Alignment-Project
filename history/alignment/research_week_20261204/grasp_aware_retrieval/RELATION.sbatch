#!/bin/bash
#SBATCH --job-name=cosmos-scene-relations
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=42G
#SBATCH --time=00:50:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_aware_retrieval/relation-physics-%j.log
set -eu
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
base=alignment/research_week_20261204/grasp_aware_retrieval
out="$base/relation_CPU_$SLURM_JOB_ID"
mkdir "$out"
pids=()
for t in {0..9}; do
    phase1/envs/models/bin/python -Bu -m research_week_20261204.grasp_aware_retrieval.relation "$t" "$out" "$1" "$2" > "$out/part-$t.log" 2>&1 &
    pids+=("$!")
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
if ((failed)); then exit 1; fi
phase1/envs/models/bin/python -B -m research_week_20261204.grasp_aware_retrieval.relation report "$out"
