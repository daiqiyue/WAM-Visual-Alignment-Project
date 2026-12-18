"""Evaluate the fixed waypoint endpoint with the existing native closed-loop runner."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as renderer_checked
from v133_new_visual_motion import development as runner

from .train import ASSETS, BASE, EVAL_BYTES, LAST, OUT as TRAIN, checked as fit_plan, read


OUT=BASE/'development'
PLAN=OUT/'plan.json'
ARM='event_waypoint_alignment'
ASSET_ROOT=ASSETS/'evaluation'


def freeze(job):
    p=fit_plan()
    manifest,protocol=reference.checked()
    assert p['protocol']==protocol['identity_sha256'] and p['cases']==manifest['case_ids']
    path=TRAIN/f'GPU_{job}/completed.json'
    result=read(path)
    assert result['status']=='full_clean_waypoint_alignment_complete' and result['plan_sha256']==p['identity_sha256']
    assert result['new_updates']==5000 and result['coverage']['unique_episodes']==308
    assert result['coverage']['split']=='train' and not result['Plus_data_used'] and not result['teacher_or_aux_in_policy']
    assert sha(path.with_name('updates.jsonl'))==result['updates_sha256']
    assert result['new_rollouts']==0 and [r['step'] for r in result['checkpoints']]==[7500,LAST]
    point=result['selected']
    assert point==result['checkpoints'][-1] and point['full_restore_exact']
    for f,h in ((point['receipt']['path'],point['receipt']['sha256']),(point['auxiliary'],point['auxiliary_sha256']),
                (point['validation'],point['validation_sha256'])):
        assert sha(f)==h
    files=(Path(__file__),Path(runner.__file__),BASE/'DEVELOPMENT_GPU.sbatch',CONTRACT,reference.MANIFEST,
           path,ROOT/'alignment/cosmos_eval_shard.py')
    record=dict(utc=now(),cases=p['cases'],protocol=p['protocol'],training_plan=p['identity_sha256'],point=point,
                control_10k=p['control_10000']['receipt']['sha256'],clean_fixture=manifest['fixtures']['clean_t00_i07'],
                renderer=renderer_checked(CONTRACT)['identity_sha256'],sources={str(f):sha(f) for f in files})
    record['identity_sha256']=digest(record)
    write(PLAN,record)


def write_with_origin(path, value):
    # Keep the same shared audit and explicitly tag the new policy's records.
    if Path(path).parent==OUT and Path(path).name.startswith('verified_shard'):
        assert all(item['arm']==ARM for item in value['rows'])
        for item in value['rows']:
            item['source']='v137 fixed LIBERO-10 and LIBERO-Plus development'
    write(path,value)


def run(shard):
    with patch.multiple(runner,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSET_ROOT=ASSET_ROOT,
                        EVAL_BYTES=EVAL_BYTES,TRAIN=TRAIN,fit_plan=fit_plan,write=write_with_origin):
        if shard is not None:
            runner.score(shard)
            return
        runner.dispatch()


def prepare():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+28_000
        while not PLAN.exists() and time.monotonic()<deadline:
            submission=TRAIN/'submission.json'
            if submission.exists():
                job=read(submission)['training_job']
                observed=observe(job)
                if observed==('COMPLETED','0:0'):
                    proof=TRAIN/f'GPU_{job}/short_qualification.json'
                    assert read(proof)['job']==job
                    if not read(proof)['eligible_for_remainder']:
                        write(OUT/'prepare_status.json',dict(utc=now(),job=job,status='short_training_needs_review'))
                        return False
                    freeze(job)
                    break
                if observed[0] not in reference.LIVE:
                    write(OUT/'prepare_status.json',dict(utc=now(),job=job,state=list(observed),status='training_terminal_requires_review'))
                    return False
            time.sleep(45)
        assert PLAN.exists(), 'Controller interval ended while waiting for actual candidate weights'
    return True


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--shard',type=int,choices=range(7))
    options=cli.parse_args()
    if options.shard is not None or prepare():
        run(options.shard)
