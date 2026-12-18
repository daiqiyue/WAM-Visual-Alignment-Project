"""Authenticate an actual allocated GPU before importing policy code."""
import argparse
import os
import traceback
from unittest.mock import patch
from .common import BASE, write


def main():
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=('qualify','train'))
    cli.add_argument('--arm');args=cli.parse_args()
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    allocation=live_allocation()
    print('REFERENCE_ALIGNMENT_ALLOCATION',allocation,flush=True)
    try:
        with patch.object(common,'allocation',live_allocation):
            if args.stage=='qualify':
                from .qualification import qualify
                qualify()
            else:
                from .segments import run
                run(args.arm)
    except BaseException as error:
        write(BASE/'failures'/f'{os.environ["SLURM_JOB_ID"]}_{args.stage}.json',dict(
          status='failed',type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),
          allocation=allocation,scored_rollouts=0,retained_updates='see durable stage status and logs'))
        raise


if __name__=='__main__':main()
