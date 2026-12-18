"""Actual one-H100 allocation required even for the pre-staging GPU gate."""
import argparse
import sys
from .contract import HERE, allocation, gate, read


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    allocation(); plan, training = gate()
    proof = read(HERE / 'CPU_preflight.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256'] and 'torch' not in sys.modules
    if args.check_only:
        print('Read-only C0 interface probe allocation/source/input gates passed', flush=True)
        return
    from .measure import run
    run(plan, training)


if __name__ == '__main__':
    main()

