#!/bin/bash
#SBATCH --job-name=cosmos-current-spatial-envelope
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=92G
#SBATCH --time=00:45:00
#SBATCH --time-min=00:19:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v375_current_spatial_envelope/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
phase1/envs/models/bin/python -B - <<'PY'
import torch
from v375_current_spatial_envelope import spatial

torch.use_deterministic_algorithms(True)
torch.manual_seed(375)
x = torch.randn(12, 8, 2, 8, 64, device="cuda")
y = torch.randn(6, 3, 8, 2, 8, 64, device="cuda")
mid, scale, limit = spatial.estimate(x, y)
assert mid.shape == scale.shape == x.shape[1:] and limit.shape == (8, 2)
torch.testing.assert_close(limit, spatial.distance(y,mid,scale).max(1).values.max(0).values)
print("DETERMINISTIC_CUDA_ENVELOPE_KERNELS_OK",flush=True)
PY
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
phase1/envs/models/bin/python -B -u -m v375_current_spatial_envelope.fit_and_screen run
