import argparse
from .common import MODES,selected_plan


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    from v21.resource import allocation
    allocation();plan=selected_plan(a.shard);assert a.mode in [m['mode'] for m in plan['models']]
    if a.check_only:return
    from .evaluator import run
    run(a.mode,a.shard)


if __name__=='__main__':main()
