"""Read real allocation, qualified sources and full5000 admission before Torch."""
import argparse
import sys
from v21.resource import allocation
from .common import EV, selected_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shard', type=int, choices=range(4), required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    allocation()
    plan = selected_plan(args.shard)
    assert 'torch' not in sys.modules and len(plan['cases']) == 10
    if args.check_only:
        print('Actual full5000 admission and CPU source qualification passed; fixed10 cases; no outcome selected', flush=True)
        return
    from .evaluator import run
    run(args.shard)


if __name__ == '__main__': main()
