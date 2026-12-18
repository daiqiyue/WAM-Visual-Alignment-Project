#!/bin/bash
#SBATCH --job-name=cosmos-three-mean-qualification-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/teacher_mean_alignment/audit-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
phase1/envs/models/bin/python -B -u -m teacher_mean_alignment.audit_qualification
