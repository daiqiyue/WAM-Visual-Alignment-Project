#!/bin/bash
#SBATCH --job-name=cosmos-joint-direct-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:35:00
#SBATCH --output=alignment/v473_joint_geometric_closedloop/pair-%j.log
set -euo pipefail
root=alignment/v473_joint_geometric_closedloop
scope="$1"
shift
while [[ $# -ge 3 ]]; do
    [[ -s "$root/development/$1/verified_shard$2.json" ]] || bash "$root/CPU.sbatch" audit "$1" "$2" "$3"
    shift 3
done
[[ $# -eq 0 ]]
exec bash "$root/CPU.sbatch" compare "$scope"
