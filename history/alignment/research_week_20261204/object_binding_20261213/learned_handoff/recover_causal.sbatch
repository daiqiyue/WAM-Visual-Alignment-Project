#!/bin/bash
#SBATCH --job-name=cosmos-causal-gate-fallback
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=4
#SBATCH --mem=90G
#SBATCH --time=00:32:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/learned_handoff/recovery-causal-%j.log
set -euo pipefail
root=alignment/research_week_20261204/object_binding_20261213/learned_handoff
shard=$1
prior=$2
shift 2
reuse=()
if test -s "$root/runs/causal_${prior}/results.jsonl"; then
    reuse=(--prior "$root/runs/causal_${prior}")
fi
bash "$root/causal.sbatch" "$shard" --reference "$@" "${reuse[@]}"
