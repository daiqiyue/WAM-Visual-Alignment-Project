#!/bin/bash
#SBATCH --job-name=cosmos-vjepa-cpu-result-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v514_short_phase_teacher_cpu/audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
exec python3 -B -u -m v514_short_phase_teacher_cpu.audit
