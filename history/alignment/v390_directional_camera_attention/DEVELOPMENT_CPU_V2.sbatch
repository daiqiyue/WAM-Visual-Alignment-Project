#!/bin/bash
#SBATCH --job-name=cosmos-directional-attention-dispatch-v2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v390_directional_camera_attention/development-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u - "$1" <<'PY'
from pathlib import Path
from unittest.mock import patch
import sys

from v390_directional_camera_attention import development

read = development.read
with patch.object(development, 'read', lambda path: read(Path(path))), development.branch():
    development.original.dispatch(sys.argv[1])
PY
