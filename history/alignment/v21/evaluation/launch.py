"""One allocated H100 and actual full-admission gates before Torch import."""
import argparse
import sys
from v21.resource import allocation
from .common import MODES, selected_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--shard', type=int, choices=range(4), required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    allocation()
    plan = selected_plan(args.shard)
    assert 'torch' not in sys.modules and len(plan['cases']) == 10
    if args.check_only:
        print('v21 actual two5000 admissions/source/allocation passed; fixed10 cases', flush=True)
        return
    from .evaluator import run
    run(args.mode, args.shard)


if __name__ == '__main__':
    main()
