#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=16:00:00
#SBATCH --no-requeue
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$1" in
  medoid) exec phase1/envs/models/bin/python -B -u -c 'from v124_future_noise_medoid.recover_magick_environment import environment, dispatch; environment(); dispatch()' ;;
  motion-prior) exec phase1/envs/models/bin/python -B -u -m v128_clean_motion_prior.adaptive_development ;;
  noise-consistency) exec phase1/envs/models/bin/python -B -u -m v126_future_noise_consistency.development ;;
  visual-motion-labels) exec phase1/envs/models/bin/python -B -u -m v133_new_visual_motion.mine ;;
  *) exit 2 ;;
esac
