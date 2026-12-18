#!/bin/bash
#SBATCH --job-name=cosmos-flow-command-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v363_shared_noise_flow/readback-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -m v363_shared_noise_flow.composition_readback \
    alignment/v363_shared_noise_flow/development/paired_commands.json --require-complete
