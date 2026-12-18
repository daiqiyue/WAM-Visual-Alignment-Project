"""No torch before exact source, budget and actual allocation guards."""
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
    plan = json.loads((BASE / 'evidence/control1000_plan.json').read_text())
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert len(plan['models']) == 2 and all(m['step'] == 1000 for m in plan['models'])
    assert plan['max_new_rollouts'] == 60 and len(plan['cases']) == plan['trials_per_model'] == 30
    assert plan['maximum_cohort_GPU_seconds'] <= 18000 and not plan['original_parent2000_completed']
    for name, expected in {**plan['sources'], **plan['evidence_sha256']}.items(): assert sha(ROOT / name) == expected, name
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    plan = gate(); assert 'torch' not in sys.modules
    check_allocation({'GPU_caps_seconds': {'training': plan['max_GPU_seconds']}}, 'full')
    raw = subprocess.run(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], capture_output=True, text=True, check=True, timeout=20).stdout
    fields = dict(s.split('=', 1) for s in raw.split() if '=' in s)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0'
    if args.check_only:
        print('Passed paired1000 actual source/allocation/budget guard before torch', flush=True); return
    from .evaluator import run
    run(plan)


if __name__ == '__main__': main()
