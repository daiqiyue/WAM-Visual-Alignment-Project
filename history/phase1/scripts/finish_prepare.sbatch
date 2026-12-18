#!/bin/bash
#SBATCH --job-name=wam-inputs
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=phase1/evidence/inputs-%j.log
set -euo pipefail
export PIP_NO_CACHE_DIR=1
export TMPDIR="$PWD/phase1/envs/tmp"
phase1/envs/models/bin/python -m pip install -r phase1/configs/inference-requirements.txt
phase1/envs/models/bin/python -m pip freeze > phase1/evidence/model-environment.lock.txt
phase1/envs/models/bin/python phase1/scripts/prepare_cases.py
phase1/envs/models/bin/python - <<'PY'
from pathlib import Path
import yaml
root=Path('phase1').resolve()
libero=root/'vendor/LIBERO/libero/libero'
config={'benchmark_root':str(libero),'bddl_files':str(libero/'bddl_files'),'init_states':str(libero/'init_files'),'assets':str(libero/'assets'),'datasets':str(root/'assets')}
(root/'configs/libero').mkdir(exist_ok=True)
(root/'configs/libero/config.yaml').write_text(yaml.safe_dump(config))
PY
