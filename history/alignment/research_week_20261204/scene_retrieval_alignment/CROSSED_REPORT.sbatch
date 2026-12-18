#!/bin/bash
#SBATCH --job-name=cosmos-crossed-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/scene_retrieval_alignment/crossed-report-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu -m research_week_20261204.scene_retrieval_alignment.crossed_layout summary
phase1/envs/models/bin/python -Bu - <<'PY'
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import HERE,read,sha

result = HERE/'crossed_layout_results/verified.json'
d = read(result)
assert d['plus_training_inputs']==d['unseen_test_inputs']==0
assert len(d['rows'])==12 and len(d['assets'])==24
csv = result.with_name('cases.csv')
assert d['csv']==sha(csv)
files = dict(d['assets'])
files.update({str(result):sha(result),str(csv):sha(csv)})
publish(HERE,files,'crossed_layout_dec05','crossed_layout_shared_receipt.json')
PY
