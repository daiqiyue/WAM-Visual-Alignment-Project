"""Run the fixed unchanged clean and LIBERO-Plus cases after real training."""

from argparse import ArgumentParser
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import now, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v173_full_motion_alignment import development
from v195_clean_action_response.screen import read

from .production import ARM, ASSETS, BASE, EVAL_BYTES, LAST, OUT as TRAIN, capacity, checked


OUT=BASE/'development'
PLAN=OUT/'plan.json'


def wait_for_endpoint():
    OUT.mkdir(exist_ok=True)
    submitted=TRAIN/'submission.json'
    if not submitted.exists():
        write(OUT/'not_run.json',dict(utc=now(),admission=read(TRAIN/'admission.json')))
        return False
    job=read(submitted)['training_job']
    while True:
        terminal=observe(job)
        if terminal==('COMPLETED','0:0'):
            p=checked()
            with storage_snapshot_lock():
                prospect=capacity(p['capacity_forecast'],eval_needed=True)
                write(OUT/'evaluation_capacity.json',prospect)
                if prospect['admitted']:
                    return True
        elif terminal[0] not in reference.LIVE:
            write(OUT/'not_run.json',dict(utc=now(),training_job=job,terminal=terminal))
            return False
        time.sleep(90)


def tag(path,value):
    if Path(path).name.startswith('verified_shard'):
        for r in value['rows']:
            assert r['arm']==ARM
            r['source']='v202 fixed native action policy trained on original clean LIBERO-10'
    write(path,value)


def execute(shard):
    if shard is None and not wait_for_endpoint():
        return
    with patch.multiple(development,BASE=BASE,OUT=OUT,PLAN=PLAN,TRAIN=TRAIN,ARM=ARM,ASSETS=ASSETS,EVAL_BYTES=EVAL_BYTES,
                        LAST=LAST,fit_plan=checked,tag=tag):
        development.execute(shard)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--shard',type=int,choices=range(7));execute(p.parse_args().shard)
