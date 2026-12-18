"""Use the same fixed closure and transport as the blind sensor correction."""

from argparse import ArgumentParser
from unittest.mock import patch

from v386_clean_sensor_calibration import development as shared
from . import filter,screen


def run(mode,first,second):
    base=screen.BASE; output=base/"development"
    with patch.multiple(shared,BASE=base,OUT=output,REGISTRY=output/"registry.json",
                        ARM="multiscale_luminance",screen=screen,filter=filter):
        if mode=="dispatch":
            shared.dispatch(first,second)
        else:
            shared.score(first,int(second))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("dispatch","score"));cli.add_argument("first");cli.add_argument("second")
    a=cli.parse_args();run(a.mode,a.first,a.second)
