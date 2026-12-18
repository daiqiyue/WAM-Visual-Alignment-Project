#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --job-name=ol-posflow
#SBATCH --constraint=platinum8462y+
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=4
#SBATCH --mem=68G
#SBATCH --time=00:40:00
#SBATCH --open-mode=append
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215/log-%j.txt
set -euo pipefail
umask 077
ulimit -c 0
export LOC="/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/second_grasp"
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME" MPLCONFIGDIR="$HOME" TORCH_HOME="$HOME"
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
export __GL_THREADED_OPTIMIZATIONS=0 __GL_SHADER_DISK_CACHE=0
g="/path/to/Conv_AI/alignment/research_week_20261204/contact_flow_20261215"
base=alignment/research_week_20261204/object_binding_20261213
export PYTHONPATH="$g:/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215:/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/..:$PWD/$base/contact_deadline:$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
if [[ "$1" == actor* ]];then
    phase1/envs/models/bin/python -Bu "$g/renderer.py" "$2"
    stage="/tmp/researcher_cosmos_${SLURM_JOB_ID}"
    export DIT4DIT_ROBOT_DIR="$stage/robot"
    phase1/envs/models/bin/python -Bu "$g/node_copy.py"
    trap 'phase1/envs/models/bin/python -Bu "$g/node_copy.py" finish' EXIT
    export OMP_NUM_THREADS=4 PYTHONPATH="$g:/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215:/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/label_value_20261215/native_transfer_20261215/named/response_20261215/..:$PWD/$base/contact_deadline:$PYTHONPATH"
fi
phase1/envs/models/bin/python -Bu "$g/$1.py" "${@:2}"
