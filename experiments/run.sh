#!/usr/bin/env bash
# Run only inside a fresh tree made by prepare.py.
set -euo pipefail
cd "$(dirname "$0")"
test -f alignment/configs/C0.json || { echo "Run prepare.py first." >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
py=phase1/envs/models/bin/python
if [[ "$1" == doctor || "$1" == evaluate ]]; then
    if [[ -d "$PWD/alignment/env_overlay/native/root/usr/lib64" ]]; then
      export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
      export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
      export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
      export LD_LIBRARY_PATH="$MAGICK_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi
case "$1" in
  doctor)
    export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    export PYTHONPATH="$PWD/phase1/vendor/DiT4DiT:$PWD/alignment/vendor/S-VAM/Depth-Anything-3/src:$PYTHONPATH"
    "$py" -B -u - <<'PY'
from wand.api import library
from wand.version import MAGICK_VERSION
print(MAGICK_VERSION)
from huggingface_hub import hf_hub_download
import cv2, av, skimage, mujoco, torch
from diffusers import Cosmos2_5_PredictBasePipeline
from DiT4DiT.model.framework.DiT4DiT import DiT4DiT
from transformers import DINOv3ViTModel, Dinov2WithRegistersModel
from depth_anything_3.model.dinov2.dinov2 import DinoV2
print("Model and simulator imports passed. CUDA and EGL rendering require a separate GPU check.")
PY
    exit ;;
  check)
    export CUDA_VISIBLE_DEVICES=""
    "$py" -B -m v3.test_data
    "$py" -B -m v3.test_correspondence
    "$py" -B verify_data.py
    exit ;;
  audit|targets|fit|distill|test|train|wrist-base|wrist|evaluate) ;;
  *) echo "Choose doctor, check, audit, targets, fit, distill, test, train, wrist-base, wrist or evaluate." >&2; exit 2 ;;
esac
"$py" -B -c 'from wrappers.models import assert_compute_node; assert_compute_node()'
export OMP_NUM_THREADS=8
if [[ "$1" != fit && "$1" != distill ]]; then
  "$py" -B -c 'from stage_robot import stage_robot; stage_robot()'
  export DIT4DIT_ROBOT_DIR="/tmp/dml_$(id -u)_cosmos_$SLURM_JOB_ID/robot"
fi
case "$1" in
  audit) "$py" -u -m v3.audit_interface ;;
  targets) shift; "$py" -u -m v3.generate_targets "$@" ;;
  fit) "$py" -u -m v3.svam_entry fit_decouplers --updates 1024 ;;
  distill)
    seed="$2"
    test ! -e "alignment/v3/outputs/distillation/seed$seed/status.json"
    if [[ "$seed" == 0 ]]; then
      "$py" -u -m v3.svam_entry distill --updates 8000
    else
      "$py" -u -m v3.formal_distill --seed "$seed" --updates 8000
    fi ;;
  test|train)
    mode="$2"
    seed="${3:-0}"
    [[ "$seed" =~ ^[012]$ ]] || exit 2
    "$py" -c 'import json,sys; assert sys.argv[1] in json.load(open("formal_config_v3.json"))["methods"]' "$mode"
    if [[ "$mode" == robustwam_cosmos && ! -f alignment/assets/facebook/dinov3-vitb16-pretrain-lvd1689m/model.safetensors ]]; then
      echo "Robust-WAM requires DINOv3 access. Repeat the models stage without the skip option." >&2
      exit 1
    fi
    args=(--mode "$mode" --weight 0.1)
    if [[ "$mode" == svam_cosmos ]]; then
      dir="alignment/v3/outputs/distillation/seed$seed"
      "$py" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"]=="completed" and d["updates"]==8000 and d["heldout_improved"]' "$dir/status.json"
      args+=(--decoupler "$dir/best.pt")
    fi
    if [[ "$1" == test ]]; then
      entry=(v3.tests_correctness)
      if [[ "$mode" == svam_* ]]; then entry=(v3.svam_entry tests_correctness); fi
    else
      entry=(v3.formal_train)
      if [[ "$mode" == svam_* ]]; then entry=(v3.formal_svam_train); fi
      args+=(--seed "$seed" --updates 5000)
    fi
    "$py" -u -m "${entry[@]}" "${args[@]}" ;;
  wrist-base) "$py" -u -m wrist.base ;;
  wrist) shift; "$py" -u -m wrist.train "$@" ;;
  evaluate)
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    shift; "$py" -u rollout.py "$@" ;;
esac
