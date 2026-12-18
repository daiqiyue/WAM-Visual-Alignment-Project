"""Read-only existing final checkpoints; exact source and allocation gates."""
import argparse
import sys
from pathlib import Path
from v18.training_common import ROOT, load_plan, read, sha, digest
from v18.teacher_contract import allocation

HERE = Path(__file__).resolve().parent


def gate():
    training = load_plan(); plan = read(HERE / 'plan.json')
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert plan['training_plan_sha256'] == training['identity_sha256']
    for name, expected in plan['sources'].items(): assert sha(ROOT / name) == expected, name
    for model in plan['models']:
        for state in model['states']:
            if state['step']: assert sha(state['checkpoint']) == state['sha256']
    return plan


def main():
    p = argparse.ArgumentParser(); p.add_argument('--check-only', action='store_true'); args = p.parse_args()
    allocation(); plan = gate(); proof = read(HERE / 'CPU_preflight.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256'] and 'torch' not in sys.modules
    if args.check_only:
        print('Actual admitted5000 weights, fixed20 validation and one-H100 source gates passed', flush=True); return
    from .measure import run
    run(plan)


if __name__ == '__main__':
    main()
