#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=15:00:00
#SBATCH --no-requeue
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
case "${1:?controller name required}" in
  interpolated) module=v121_adapter_interpolation.evaluation ;;
  effective_video)
    phase1/envs/models/bin/python -B -m v122_effective_video_merge.evaluate_gpu --help
    module=v122_effective_video_merge.direct ;;
  weighted_fit) module=v119_wrist_change.dispatch_fit ;;
  weighted_eval) module=v119_wrist_change.dispatch_paired ;;
  retry_interpolated) module=v122_effective_video_merge.recover_interpolated ;;
  retry_effective) module=v122_effective_video_merge.revise_claim_key ;;
  retry_effective_renderer) module=v122_effective_video_merge.recover_effective ;;
  recover_native) exec phase1/envs/models/bin/python -B -u -m v122_effective_video_merge.recover_existing native ;;
  recover_patch) exec phase1/envs/models/bin/python -B -u -m v122_effective_video_merge.recover_existing patch ;;
  *) exit 2 ;;
esac
exec phase1/envs/models/bin/python -B -u -m "$module"
