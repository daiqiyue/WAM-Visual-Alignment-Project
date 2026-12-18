"""Sources and actual allocation gates before importing Torch/native policy."""
import argparse
import sys
from v18.teacher_contract import allocation
from .common import MODES,selected_plan


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--check-only',action='store_true');p.add_argument('--resume',action='store_true');args=p.parse_args()
    allocation();plan=selected_plan();assert 'torch' not in sys.modules
    assert any(m['mode']==args.mode for m in plan['models'])
    if args.check_only:print('Both fixed5000 models/source/one-H100 gates passed before Torch',flush=True);return
    from .evaluator import run
    run(args.mode,resume=args.resume)


if __name__=='__main__':main()
