"""Reject login-node GPU use before torch import; require actual CPU/smoke gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from v8.continue_budgeted import check_allocation

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def gate(phase):
    plan = json.loads((BASE / 'evidence/smoke_plan.json').read_text())
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in {**plan['sources'], **plan['proof_sha256']}.items():
        assert sha(ROOT / name) == expected, name
    proof = json.loads((BASE / 'evidence/cpu_native.json').read_text())
    assert proof['status'] == 'passed_actual_native_head_CPU' and not proof['CUDA_initialized']
    assert plan['prior_cohort_GPU_seconds'] == 11737 and plan['cohort_max_GPU_seconds'] == 18000
    assert plan['prior_cohort_GPU_seconds'] + plan['GPU_caps_seconds']['smoke'] <= 18000
    assert plan['updates'] == {'smoke': 16, 'full': 2000}
    if phase == 'full':
        path = BASE / 'evidence/pilot_admission.json'
        admission = json.loads(path.read_text())
        assert admission['status'] == 'passed_actual_smoke_and_cost'
        assert admission['plan_sha256'] == plan['identity_sha256']
        assert admission['inherit_smoke_weights'] is False
        assert admission['maximum_cohort_GPU_seconds'] <= 18000
        assert admission['estimated_training_seconds'] <= plan['GPU_caps_seconds']['training']
        for name, expected in admission['smoke_evidence_sha256'].items():
            assert sha(ROOT / name) == expected, name
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    plan = gate(args.phase); assert 'torch' not in sys.modules
    check_allocation(plan, args.phase)
    raw = subprocess.run(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], capture_output=True, text=True, check=True, timeout=15).stdout
    fields = dict(p.split('=', 1) for p in raw.split() if '=' in p)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0'
    (BASE / 'evidence' / f'allocation_{os.environ["SLURM_JOB_ID"]}.json').write_text(json.dumps(dict(
        phase=args.phase, fields=fields, before_torch_import=True, plan_sha256=plan['identity_sha256']), indent=2) + '\n')
    if args.check_only:
        print('Passed v12 source/allocation guard before torch import', flush=True); return
    import torch
    assert torch.cuda.device_count() == 1
    prop = torch.cuda.get_device_properties(0)
    assert 'H100' in prop.name and prop.total_memory >= 75 * 1024 ** 3
    from .driver import run_plan
    run_plan(plan, args.phase)


if __name__ == '__main__': main()
