#!/bin/bash
#SBATCH --job-name=cosmos-clean-absolute-kv-schema-recovery
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --constraint=platinum8462y+
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/absolute_kv_teacher_feasibility/recovery_schema/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -B -u -m v499_authorized_ice_evaluation.dispatch preflight
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
phase1/envs/models/bin/python -B -u -m absolute_kv_teacher_feasibility.recovery_schema.run run
