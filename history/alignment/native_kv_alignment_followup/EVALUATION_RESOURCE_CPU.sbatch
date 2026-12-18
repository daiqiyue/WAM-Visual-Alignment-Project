#!/bin/bash
#SBATCH --job-name=cosmos-native-kv-own-resource-bridge
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_alignment_followup/evaluation-resource-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
python -B -u -m native_kv_alignment_followup.evaluation_resource_bridge
