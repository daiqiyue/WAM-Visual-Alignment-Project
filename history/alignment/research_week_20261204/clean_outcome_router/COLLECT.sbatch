#!/bin/bash
#SBATCH --job-name=cosmos-outcome-router
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/clean_outcome_router/collect-%j.log
set -euo pipefail
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
if [[ "${1:-}" == development ]]; then
    phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_outcome_router.development "${2:-${SLURM_ARRAY_TASK_ID:?}}"
elif [[ "${1:-}" == recovery ]]; then
    phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_outcome_router.recover "${2:?}"
elif [[ "${1:-}" == precision ]]; then
    shift
    phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_outcome_router.recover_precision "$@"
elif [[ "${1:-}" == precision-isolation ]]; then
    phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_outcome_router.precision_isolation_probe
elif [[ "${1:-}" == isolated-task9 ]]; then
    phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_outcome_router.recover_isolated
else
    phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_outcome_router.collect "${1:-${SLURM_ARRAY_TASK_ID:?}}"
fi
