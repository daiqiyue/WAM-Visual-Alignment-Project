"""Bind the previously local validation helper without changing either fit plan."""

import sys
from unittest.mock import patch

from v218_proprio_memory_projection.screen import losses

from . import experiment


def run(*args):
    with patch.object(experiment.train,"losses",losses,create=True):
        return experiment.run(*args)


if __name__=="__main__":
    run(*sys.argv[1:])
