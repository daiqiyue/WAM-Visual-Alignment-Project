import argparse
import sys
from v21.resource import allocation
from .common import selected_plan

def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=range(4),required=True)
    p.add_argument('--check-only',action='store_true');args=p.parse_args();allocation()
    plan=selected_plan(args.shard);assert 'torch' not in sys.modules and len(plan['cases'])==10
    if args.check_only:print('Qualified fixed5000 and CPU evaluation contract; not an outcome');return
    from .evaluator import run
    run(args.shard)

if __name__=='__main__':main()
