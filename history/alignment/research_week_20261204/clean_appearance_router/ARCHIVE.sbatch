#!/bin/bash
#SBATCH --job-name=cosmos-appearance-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/clean_appearance_router/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
base="$PWD/alignment/research_week_20261204/clean_appearance_router"
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.development report
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.analyze
phase1/envs/models/bin/python -Bu - "$base" <<'PY'
import gzip
import hashlib
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha

base=Path(sys.argv[1])
fit=base/'fit_7581249'
result=base/'development_results'
check=read(fit/'verified.json')
summary=read(result/'verified.json')
assert len(summary['rows'])==140 and not summary['plus_training_inputs']
assert hashlib.sha256(gzip.decompress((fit/'weights.json.gz').read_bytes())).hexdigest()==check['weights']
assert sha(result/'cases.csv')==summary['csv'] and sha(base/'development_lock.json')==summary['lock']
files=(fit/'weights.json.gz',fit/'verified.json',base/'development_lock.json',result/'verified.json',result/'cases.csv',
       result/'analysis.json',result/'findings.md',base/'paired_actor_headroom.json')
publish(base,{str(p):sha(p) for p in files},'clean_appearance_router_dec05','shared_receipt.json')
PY
