"""Score the fixed endpoint after approving its separate evaluation allowance."""

from argparse import ArgumentParser
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import now, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v173_full_motion_alignment import development

from .production import ARM, ASSETS, BASE, EVAL_BYTES, LAST, OUT as TRAIN, checked, read
from .storage import capacity


OUT = BASE / 'development'
PLAN = OUT / 'plan.json'


def wait_for_capacity():
    OUT.mkdir(exist_ok=True)
    submission = TRAIN / 'submission.json'
    if not submission.exists():
        write(OUT / 'not_run.json', dict(utc=now(), admission=read(TRAIN / 'admission.json')))
        return False
    job = read(submission)['training_job']
    gate = OUT / 'evaluation_capacity.json'
    while True:
        observed = observe(job)
        if observed == ('COMPLETED', '0:0'):
            plan = checked()
            with storage_snapshot_lock():
                result = capacity(plan['capacity_forecast'], evaluation=True)
                write(gate, result)
            if result['admitted']:
                return True
        elif observed[0] not in reference.LIVE:
            write(OUT / 'not_run.json', dict(utc=now(), job=job, terminal=observed))
            return False
        time.sleep(90)


def provenance(path, value):
    if Path(path).name.startswith('verified_shard'):
        for row in value['rows']:
            assert row['arm'] == ARM
            row['source'] = 'v191 unchanged native deployment on fixed clean and exposed LIBERO-Plus development cases'
    write(path, value)


def execute(shard):
    if shard is None and not wait_for_capacity():
        return
    with patch.multiple(development, BASE=BASE, OUT=OUT, PLAN=PLAN, TRAIN=TRAIN, ARM=ARM, ASSETS=ASSETS,
                        EVAL_BYTES=EVAL_BYTES, LAST=LAST, fit_plan=checked, tag=provenance):
        development.execute(shard)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--shard', type=int, choices=range(7))
    execute(cli.parse_args().shard)
