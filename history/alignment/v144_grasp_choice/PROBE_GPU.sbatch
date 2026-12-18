#!/bin/bash
#SBATCH --job-name=v144-grasp-choice-wrist
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v144_grasp_choice/probe-%j.log
set -euo pipefail
if ! python3 -c 'import json,sys; p=json.load(open("alignment/v144_grasp_choice/plan.json")); sys.exit(0 if p["qualified_support"] else 4)'; then
    echo 'Clean matched-pair support did not meet the locked coverage requirements.'
    exit 4
fi
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
phase1/envs/models/bin/python -B -u -m v144_grasp_choice.probe
