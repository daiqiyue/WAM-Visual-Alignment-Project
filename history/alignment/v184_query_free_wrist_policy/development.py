"""Score the wrist objective under the archived matched native protocol."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import write
from v173_full_motion_alignment import development

from .production import ARM, ASSETS, BASE, EVAL_BYTES, LAST, OUT as TRAIN, checked


OUT = BASE / 'development'
PLAN = OUT / 'plan.json'


def provenance(path, value):
    if Path(path).name.startswith('verified_shard'):
        for row in value['rows']:
            assert row['arm'] == ARM
            row['source'] = 'v184 unchanged native inference on fixed clean and exposed LIBERO-Plus development cases'
    write(path, value)


def execute(shard):
    with patch.multiple(development, BASE=BASE, OUT=OUT, PLAN=PLAN, TRAIN=TRAIN, ARM=ARM, ASSETS=ASSETS,
                        EVAL_BYTES=EVAL_BYTES, LAST=LAST, fit_plan=checked, tag=provenance):
        development.execute(shard)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=int, choices=range(7))
    execute(parser.parse_args().shard)
