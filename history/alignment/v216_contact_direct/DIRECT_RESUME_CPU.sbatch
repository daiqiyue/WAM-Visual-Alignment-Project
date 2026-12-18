#!/bin/bash
#SBATCH --job-name=v216-contact-direct-native-timeout-resume
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=16:00:00
#SBATCH --output=alignment/v216_contact_direct/direct-resume-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v216_contact_direct.direct_resume run
