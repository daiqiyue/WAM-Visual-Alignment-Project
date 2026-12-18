"""Allocate/verify before importing torch or training modules."""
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def gate(phase):
    plan = json.loads((BASE / 'evidence/smoke_plan.json').read_text())
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert plan['updates'] == {'smoke': 16, 'full': 2000}
    assert sum(plan['GPU_caps_seconds'].values()) <= 18000
    for name, h in plan['sources'].items(): assert sha(ROOT / name) == h, name
    for name, h in plan['proof_sha256'].items(): assert sha(ROOT / name) == h, name
    proof = json.loads((BASE / 'evidence/cpu_preflight.json').read_text())
    assert proof['status'] == 'passed_CPU_clean_target_preservation_and_source_routes' and not proof['CUDA_initialized']
    for name, h in proof['source_sha256'].items(): assert sha(ROOT / name) == h, name
    if phase == 'full':
        admission = json.loads((BASE / 'evidence/pilot_admission.json').read_text())
        assert admission['status'] == 'passed_actual_smoke_and_cost'
        assert admission['plan_sha256'] == plan['identity_sha256']
        assert admission['actual_smoke_GPU_seconds'] + plan['GPU_caps_seconds']['training'] + plan['GPU_caps_seconds']['evaluation'] <= 18000
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    plan = gate(args.phase); assert 'torch' not in sys.modules
    check_allocation(plan, args.phase)
    raw = subprocess.run(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']],
                         capture_output=True, text=True, check=True, timeout=15).stdout
    fields = dict(p.split('=', 1) for p in raw.split() if '=' in p)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0'
    (BASE / 'evidence' / f'allocation_{os.environ["SLURM_JOB_ID"]}.json').write_text(json.dumps(dict(
        phase=args.phase, fields=fields, before_torch_import=True, plan_sha256=plan['identity_sha256']), indent=2) + '\n')
    if args.check_only:
        print('Passed source/allocation guard before torch import', flush=True); return
    import torch
    assert torch.cuda.device_count() == 1
    prop = torch.cuda.get_device_properties(0)
    assert 'H100' in prop.name and prop.total_memory >= 75 * 1024 ** 3
    from .driver import run_plan
    run_plan(plan, args.phase)


if __name__ == '__main__':
    main()
