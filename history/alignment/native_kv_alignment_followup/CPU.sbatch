#!/bin/bash
#SBATCH --job-name=cosmos-native-kv-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_alignment_followup/cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
if [[ "$1" == admit ]]; then
    phase1/envs/models/bin/python -B -u -m native_kv_alignment_followup.freeze
else
    phase1/envs/models/bin/python -B -u -m native_kv_alignment_followup.audit "$1"
fi
