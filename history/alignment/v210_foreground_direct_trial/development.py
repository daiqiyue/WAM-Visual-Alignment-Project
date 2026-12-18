"""Use the original matched direct comparison with this branch's frozen endpoint."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import write
from v207_local_foreground_continuation import development as runner

from .production import ARM,ASSETS,BASE,OUT as TRAIN,configuration


OUT=BASE/'development'
PLAN=OUT/'plan.json'


def tag(path,value):
    if Path(path).name.startswith('verified_shard'):
        for row in value['rows']:
            assert row['arm']==ARM
            row['source']='v210 direct matched test of original-clean local foreground alignment'
    write(path,value)


def execute(shard):
    with configuration(),patch.multiple(runner,BASE=BASE,OUT=OUT,PLAN=PLAN,TRAIN=TRAIN,ASSETS=ASSETS,ARM=ARM,tag=tag):
        runner.execute(shard)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--shard',type=int,choices=range(7))
    execute(cli.parse_args().shard)
