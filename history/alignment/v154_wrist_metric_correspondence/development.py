"""Evaluate only the qualified policy at the fixed 10k checkpoint."""

from argparse import ArgumentParser
import os
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer
from v133_new_visual_motion import development as runner

from .compact_video import score_cases
from .prepare import BASE, read
from .production import OUT as TRAIN, checked as fit_plan
from .storage import ASSETS, CASE_LIMIT, EVAL_BYTES


OUT=BASE/'development'
PLAN=OUT/'plan.json'
ARM='metric_wrist_correspondence'
ASSET_ROOT=ASSETS/'evaluation'


def freeze(job):
    p=fit_plan()
    manifest,protocol=reference.checked()
    point_path=TRAIN/f'GPU_{job}/completed.json'
    actual=read(point_path)
    assert actual['job']==job and actual['plan']==p['identity_sha256']
    assert actual['new_rollouts']==0 and not actual['plus_training_access']
    assert actual['new_updates']==5000 and actual['coverage']['unique_episodes']==308
    assert actual['coverage']['split']=='train' and sha(point_path.with_name('updates.jsonl'))==actual['updates_sha256']
    assert read(point_path.with_name('matched_reference_prefix.json'))['exact']==64
    option=actual['selected']
    assert option['step']==10000 and option['full_restore_exact'] and sha(option['receipt']['path'])==option['receipt']['sha256']
    assert sha(option['validation'])==option['validation_sha256']
    assert p['cases']==manifest['case_ids'] and p['protocol']==protocol['identity_sha256']
    contract=production_renderer.CONTRACT
    files=(Path(__file__),Path(runner.__file__),BASE/'DEVELOPMENT_GPU.sbatch',BASE/'compact_video.py',
           contract,reference.MANIFEST,point_path,ROOT/'alignment/cosmos_eval_shard.py')
    plan=dict(utc=now(),point=option,cases=p['cases'],protocol=p['protocol'],training_plan=p['identity_sha256'],
              control_10k=p['native_10k']['receipt']['sha256'],clean_fixture=manifest['fixtures']['clean_t00_i07'],
              renderer=production_renderer.checked(contract)['identity_sha256'],
              video_export=dict(width=384,height=192,fps=20,policy_observations_native=True,all_frames_retained=True),
              sources={str(f):sha(f) for f in files})
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)


def tagged_write(path,value):
    if Path(path).parent==OUT and Path(path).name.startswith('verified_shard'):
        assert all(row['arm']==ARM for row in value['rows'])
        for row in value['rows']:
            row['source']='v154 fixed clean and exposed Plus development; compact same-frame-rate video'
    write(path,value)


def compact_budget(*args,**kwargs):
    from v112_fresh_head_evaluation.budget import Budget

    kwargs['per_case']=CASE_LIMIT
    return Budget(*args,**kwargs)


def prepare():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    source=TRAIN/'submission.json'
    if not source.exists():
        status=read(TRAIN/'admission_status.json')['status']
        assert status=='short_run_not_qualified'
        write(OUT/'prepare_status.json',dict(utc=now(),status=status))
        return False
    job=read(source)['training_job']
    while not PLAN.exists():
        observed=observe(job)
        if observed==('COMPLETED','0:0'):
            freeze(job)
            return True
        if observed[0] not in reference.LIVE:
            write(OUT/'prepare_status.json',dict(utc=now(),status='training_terminal',job=job,state=observed))
            return False
        time.sleep(45)
    return True


def run(shard):
    if shard is None and not prepare():
        return
    with patch.multiple(runner,BASE=BASE,TRAIN=TRAIN,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSET_ROOT=ASSET_ROOT,
                        EVAL_BYTES=EVAL_BYTES,fit_plan=fit_plan,Budget=compact_budget,write=tagged_write):
        with patch.object(production_renderer,'score_cases',score_cases):
            if shard is None:
                runner.dispatch()
            else:
                runner.score(shard)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--shard',type=int,choices=range(7))
    run(cli.parse_args().shard)
