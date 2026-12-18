"""All sources, completed-training proof and allocation checked before torch."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from v12.launch import sha, digest
from v8.continue_budgeted import check_allocation

BASE = Path(__file__).resolve().parent; ROOT = BASE.parents[2]


def gate():
    plan = json.loads((BASE / 'evidence/control2000_plan.json').read_text())
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert plan['max_new_rollouts'] == plan['trials_per_model'] in [30, 40]
    assert len(plan['models']) == 1 and plan['models'][0]['step'] == 2000
    assert plan['maximum_cohort_GPU_seconds'] <= 18000
    for name, expected in {**plan['sources'], **plan['evidence_sha256']}.items(): assert sha(ROOT / name) == expected, name
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    plan = gate(); assert 'torch' not in sys.modules
    check_allocation({'GPU_caps_seconds': {'training': plan['max_GPU_seconds']}}, 'full')
    raw = subprocess.run(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], capture_output=True, text=True, check=True, timeout=15).stdout
    fields = dict(s.split('=', 1) for s in raw.split() if '=' in s)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0'
    if args.check_only:
        print('Passed v12 fixed development evaluation guard before torch', flush=True); return
    from .runner import run
    run()


if __name__ == '__main__': main()
