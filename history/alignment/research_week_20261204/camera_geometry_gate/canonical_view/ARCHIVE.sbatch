#!/bin/bash
#SBATCH --job-name=cosmos-canonical-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/camera_geometry_gate/canonical_view/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
phase1/envs/models/bin/python -Bu -m research_week_20261204.camera_geometry_gate.canonical_view.archive "$1"
if [ "$1" = fresh ] && [ ! -e alignment/research_week_20261204/camera_geometry_gate/canonical_view/paired_first_packet.json ]; then
    phase1/envs/models/bin/python -Bu -m research_week_20261204.camera_geometry_gate.canonical_view.paired_actions
fi
