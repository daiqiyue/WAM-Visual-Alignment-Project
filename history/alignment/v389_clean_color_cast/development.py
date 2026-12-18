"""Run the frozen chromatic correction with the locked v184 cases and actions."""

from argparse import ArgumentParser
from unittest.mock import patch

from v386_clean_sensor_calibration import development as shared
from . import filter, screen


def run(mode, first, second):
    base = screen.BASE
    output = base / 'development'
    with patch.multiple(shared, BASE=base, OUT=output, REGISTRY=output / 'registry.json',
                        ARM='clean_color_cast', screen=screen, filter=filter):
        if mode == 'dispatch':
            shared.dispatch(first, second)
        else:
            shared.score(first, int(second))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('dispatch', 'score'))
    cli.add_argument('first')
    cli.add_argument('second')
    args = cli.parse_args()
    run(args.mode, args.first, args.second)
