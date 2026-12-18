"""Resource/source admission uses only stdlib before allocated GPU imports."""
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
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    for name, expected in plan['proof_sha256'].items():
        assert sha(ROOT / name) == expected, name
    cpu = json.loads((BASE / 'evidence/cpu_checks.json').read_text())
    assert cpu['status'] == 'passed_CPU_actual_loss_and_bridge' and not cpu['CUDA_initialized']
    for name, expected in cpu['source_sha256'].items():
        assert sha(name) == expected
    if phase == 'full':
        proof = json.loads((BASE / 'evidence/pilot_admission.json').read_text())
        assert proof['status'] == 'passed_actual_smoke_and_cost'
        assert proof['plan_sha256'] == plan['identity_sha256']
        assert proof['actual_smoke_GPU_seconds'] + plan['GPU_caps_seconds']['training'] + plan['GPU_caps_seconds']['evaluation'] <= 18000
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    plan = gate(args.phase)
    assert 'torch' not in sys.modules
    check_allocation(plan, args.phase)
    job = os.environ['SLURM_JOB_ID']
    raw = subprocess.run(['scontrol', 'show', 'job', '-o', job], check=True,
                         capture_output=True, text=True, timeout=15).stdout
    fields = dict(p.split('=', 1) for p in raw.split() if '=' in p)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0', 'No silent restart of immutable attempts'
    (BASE / 'evidence' / f'allocation_{job}.json').write_text(json.dumps(dict(
        job_id=job, phase=args.phase, plan_sha256=plan['identity_sha256'],
        scheduler_fields=fields, before_torch_import=True), indent=2) + '\n')
    if args.check_only:
        print('Passed source/resource checks without torch import', flush=True)
        return
    import torch
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert 'H100' in props.name and props.total_memory >= 75 * 1024 ** 3
    from .train import run_plan
    run_plan(plan, args.phase)


if __name__ == '__main__':
    main()
