#!/bin/bash
#SBATCH --job-name=cosmos-grasp-region-pair-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:25:00
#SBATCH --output=alignment/v466_projected_grasp_closedloop/pair-cpu-%j.log
set -euo pipefail
root=alignment/v466_projected_grasp_closedloop
bash "$root/CPU.sbatch" audit task_region 0 "$1"
bash "$root/CPU.sbatch" audit shifted_region 0 "$2"
exec bash "$root/CPU.sbatch" compare
