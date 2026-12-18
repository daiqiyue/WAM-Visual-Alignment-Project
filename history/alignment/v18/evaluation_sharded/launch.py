"""Allocation/source gates before Torch; each shard runs exactly ten fixed cases."""
import argparse
import sys
from v18.teacher_contract import allocation
from .common import MODES, selected_plan


def main():
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--shard', type=int, choices=range(4), required=True)
    p.add_argument('--check-only', action='store_true'); p.add_argument('--resume', action='store_true'); args = p.parse_args()
    allocation(); plan = selected_plan(args.shard); assert 'torch' not in sys.modules
    assert len(plan['cases']) == 10
    if args.check_only:
        print('Source and one-H100 gates passed; exactly ten original fixed cases', flush=True); return
    from .evaluator import run
    run(args.mode, args.shard, args.resume)


if __name__ == '__main__':
    main()
