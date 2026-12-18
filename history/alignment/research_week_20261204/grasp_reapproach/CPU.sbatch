#!/bin/bash
#SBATCH --job-name=cosmos-grasp-reapproach
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_reapproach/probe-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out="$PWD/alignment/research_week_20261204/grasp_reapproach/CPU_$SLURM_JOB_ID"
mkdir "$out"
python_bin="$PWD/phase1/envs/models/bin/python"
module=research_week_20261204.grasp_reapproach.run
"$python_bin" -Bu -m "$module" smoke --out "$out"
export python_bin module out
seq 0 3 | xargs -n 1 -P "$SLURM_CPUS_PER_TASK" bash -c \
    '"$python_bin" -Bu -m "$module" run --shard "$1" --out "$out" > "$out/part-$1.log" 2>&1' _
"$python_bin" -Bu -m "$module" summary --out "$out"
