#!/bin/bash
#SBATCH --job-name=cosmos-vjepa-clean-phase-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v513_short_phase_teacher/audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python3 -B -u -m v513_short_phase_teacher.probe audit "$@"
