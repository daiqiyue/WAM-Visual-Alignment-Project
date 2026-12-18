"""Allocation and approved remaining budget guards before importing torch."""
import argparse
import os
import subprocess
import sys
from v8.continue_budgeted import check_allocation
from .common import HERE, pipeline, verify_plan, account, read


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    training, frozen = pipeline(authorized=True)
    plan = verify_plan(HERE / 'evidence/evaluation_plan.json')
    assert plan['pipeline_sha256'] == frozen['identity_sha256'] and plan['training_plan_sha256'] == training['identity_sha256']
    assert len(plan['models']) == 1 and plan['max_new_rollouts'] == 30 and plan['cases'] == training['cases']
    previous = sum(account(phase)['GPU_seconds'] for phase in ['smoke', 'full'])
    cap = plan['remaining_GPU_cap_seconds']; assert previous + cap + 120 <= 7200
    check_allocation({'GPU_caps_seconds': {'training': cap}}, 'full')
    raw = subprocess.check_output(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], text=True, timeout=15)
    fields = dict(s.split('=', 1) for s in raw.split() if '=' in s)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0' and 'torch' not in sys.modules
    if args.check_only:
        print('Approved new evaluation plan, sources, budget and allocation passed before torch'); return
    from .evaluator import run
    run(plan)


if __name__ == '__main__': main()
