#!/bin/bash
#SBATCH --job-name=cosmos-gate-render-recovery
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=4
#SBATCH --mem=90G
#SBATCH --time=00:38:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/learned_handoff/isolation-causal-%j.log
set -euo pipefail
ulimit -c 0
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
base=alignment/research_week_20261204/object_binding_20261213/learned_handoff
export PYTHONPATH="$PWD/$base/../contact_deadline:$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
shard=$1
prior=$2
shift 2
reuse=()
if test -s "$base/runs/causal_${prior}/results.jsonl"; then
    reuse=(--prior "$base/runs/causal_${prior}")
fi
phase1/envs/models/bin/python -Bu "$base/retry_transport.py" "$shard" --reference "$@" "${reuse[@]}"
