#!/bin/bash
#SBATCH --job-name=cosmos-edge-gated-direct-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:35:00
#SBATCH --output=alignment/v475_edge_gated_joint_policy/pair-%j.log
set -euo pipefail
root=alignment/v475_edge_gated_joint_policy
scope="$1"
shift
while [[ $# -ge 3 ]]; do
    [[ -s "$root/development/$1/verified_shard$2.json" ]] || bash "$root/CPU.sbatch" audit "$1" "$2" "$3"
    shift 3
done
[[ $# -eq 0 ]]
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v475_edge_gated_joint_policy.audit "$scope"
