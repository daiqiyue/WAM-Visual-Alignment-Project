"""Run the unchanged direct benchmark once this branch has a verified endpoint."""

from argparse import ArgumentParser
from unittest.mock import patch

from v33.common import write
from pathlib import Path

from v202_joint_response_training import development as runner

from .production import ARM,ASSETS,BASE,EVAL_BYTES,LAST,OUT as TRAIN,capacity,checked


OUT=BASE/'development'
PLAN=OUT/'plan.json'


def forecast(pending,*,eval_needed=False):
    p=checked()
    return capacity(pending,p['checkpoint_limit'],evaluate=eval_needed)


def tag(path,value):
    if Path(path).name.startswith('verified_shard'):
        for row in value['rows']:
            assert row['arm']==ARM
            row['source']='v207 fixed native policy with original-clean foreground alignment'
    write(path,value)


def execute(shard):
    with patch.multiple(runner,BASE=BASE,OUT=OUT,PLAN=PLAN,TRAIN=TRAIN,ARM=ARM,ASSETS=ASSETS,
                        checked=checked,capacity=forecast,tag=tag,EVAL_BYTES=EVAL_BYTES,LAST=LAST):
        runner.execute(shard)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--shard',type=int,choices=range(7))
    execute(cli.parse_args().shard)
