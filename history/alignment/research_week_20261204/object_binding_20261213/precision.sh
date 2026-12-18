#!/bin/bash
set -euo pipefail
folder="${1:?Experiment directory required}"
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
exec phase1/envs/models/bin/python -Bu "$folder/precision.py" run
