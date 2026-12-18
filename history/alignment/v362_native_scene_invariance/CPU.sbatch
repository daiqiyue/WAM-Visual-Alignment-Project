#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-native-natural-scene-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v362_native_scene_invariance/cpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
module_name=$1
shift
exec phase1/envs/models/bin/python -B -u -m "v362_native_scene_invariance.$module_name" "$@"
