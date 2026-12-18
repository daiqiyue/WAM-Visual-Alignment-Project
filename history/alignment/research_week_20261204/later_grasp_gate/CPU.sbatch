#!/bin/bash
#SBATCH --job-name=cosmos-later-grasp-clean
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=pace-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=7G
#SBATCH --time=00:22:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/later_grasp_gate/clean-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
work="$PWD/alignment/research_week_20261204/later_grasp_gate"
python_bin=phase1/envs/models/bin/python
module=research_week_20261204.later_grasp_gate.calibrate
if [[ "$1" == validate ]]; then
    task=${SLURM_ARRAY_TASK_ID:-$2}
    exec "$python_bin" -Bu -m "$module" validate --task "$task" --out "$work/clean_${task}_CPU_$SLURM_JOB_ID"
fi
exec "$python_bin" -Bu -m "$module" "$1"
