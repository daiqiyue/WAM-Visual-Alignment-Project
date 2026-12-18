"""Authenticate real GPU resources before importing the unchanged native runtime."""

from argparse import ArgumentParser
from unittest.mock import patch


def main():
    cli = ArgumentParser()
    cli.add_argument('stage', choices=('qualify','train'))
    args = cli.parse_args()
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    fields = live_allocation()
    print('NATIVE_KV_AUTHENTICATED_ALLOCATION',fields['JobId'],fields['NodeList'],fields['AllocTRES'],flush=True)
    with patch.object(common,'allocation',live_allocation):
        from .training import qualify, main_training
        {'qualify':qualify,'train':main_training}[args.stage]()


if __name__ == '__main__':
    main()
