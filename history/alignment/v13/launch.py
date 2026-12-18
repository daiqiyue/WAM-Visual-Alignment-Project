"""Fail before torch import without explicit new budget or actual allocation."""
import argparse
import json
import os
import subprocess
import sys
from v8.continue_budgeted import check_allocation
from .prepare import BASE, ROOT, sha, digest


def gate(phase):
    plan = json.loads((BASE / 'evidence/plan.json').read_text())
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in {**plan['sources'], **plan['evidence_sha256']}.items():
        assert sha(ROOT / name) == expected, name
    authorization = BASE / 'evidence/budget_authorization.json'
    assert authorization.exists(), 'New GPU budget not authorized; CPU preparation does not grant permission'
    approval = json.loads(authorization.read_text())
    assert approval['explicit_user_approval'] and approval['additional_GPU_seconds'] == 7200
    assert approval['plan_sha256'] == plan['identity_sha256']
    if phase == 'full':
        admission = json.loads((BASE / 'evidence/smoke_admission.json').read_text())
        assert admission['passed'] and admission['plan_sha256'] == plan['identity_sha256']
        assert admission['maximum_additional_GPU_seconds'] <= 7200
    assert 'torch' not in sys.modules
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    plan = gate(args.phase); check_allocation(plan, args.phase)
    raw = subprocess.check_output(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], text=True, timeout=15)
    fields = dict(s.split('=', 1) for s in raw.split() if '=' in s)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0'
    if args.check_only:
        print('Budget, source and allocation guards passed before torch'); return
    import torch
    assert torch.cuda.device_count() == 1
    prop = torch.cuda.get_device_properties(0)
    assert 'H100' in prop.name and prop.total_memory >= 75 * 1024 ** 3
    from .driver import run
    run(plan, args.phase)


if __name__ == '__main__': main()
