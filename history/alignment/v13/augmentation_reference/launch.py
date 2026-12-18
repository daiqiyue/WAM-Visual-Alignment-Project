"""Actual allocated node and source guards before importing neural evaluation."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from v8.continue_budgeted import check_allocation
from v13.orchestration.common import verify_plan, read, BASE as EXP

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    plan = verify_plan(BASE / 'evidence/reference_plan.json')
    approval = read(EXP / 'evidence/budget_authorization.json')
    assert approval['explicit_user_approval'] and plan['user_total_GPU_hour_cap'] is None
    assert plan['max_new_rollouts'] == len(plan['cases']) == plan['trials_per_model'] == 30
    assert len(plan['models']) == 1 and plan['models'][0]['step'] == 1000
    check_allocation({'GPU_caps_seconds': {'training': plan['max_GPU_seconds']}}, 'full')
    raw = subprocess.check_output(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], text=True, timeout=15)
    fields = dict(s.split('=', 1) for s in raw.split() if '=' in s)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0' and 'torch' not in sys.modules
    if args.check_only:
        print('Existing-checkpoint reference source/allocation guard passed before torch'); return
    from .evaluator import run
    run(plan)


if __name__ == '__main__': main()
