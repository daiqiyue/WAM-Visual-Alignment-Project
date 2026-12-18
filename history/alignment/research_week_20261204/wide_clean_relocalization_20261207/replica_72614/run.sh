#!/bin/bash
set -euo pipefail
stage="${1:?Missing experiment path}"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu "$stage/fit.py" run
