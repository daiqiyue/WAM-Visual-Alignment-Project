#!/bin/bash
#SBATCH --job-name=cosmos-texture-rank-clean-fit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v398_texture_rank_routing/fit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -c 'from v398_texture_rank_routing import gate; gate.freeze(); gate.fit()'
