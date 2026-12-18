"""Run real clean, then fixed Plus, under the established native evaluation contract."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v365_camera_isolation import development as evaluator
from v390_directional_camera_attention import development as parent
from . import screen


OUT = screen.BASE / 'development'
REGISTRY = OUT / 'registry.json'


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('dispatch', 'score'))
    cli.add_argument('first')
    cli.add_argument('second', nargs='?', type=int)
    a = cli.parse_args()
    with (patch.multiple(parent, screen=screen, OUT=OUT, REGISTRY=REGISTRY, read=lambda p: screen.read(Path(p))),
          parent.branch()):
        if a.stage == 'dispatch':
            evaluator.dispatch(a.first)
        else:
            evaluator.score(a.first, a.second)
