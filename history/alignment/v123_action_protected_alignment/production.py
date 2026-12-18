"""Lock and dispatch the two matched, retained clean-only optimizer branches."""

from argparse import ArgumentParser
import fcntl
import json
import math
import os
from pathlib import Path
import time

from v33.common import ROOT, SHARED, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v114_dino_spatial_relation.production import checked_plan as spatial_plan
from v117_wrist_spatial import production as uniform
from v119_wrist_change import production as weighted
from v119_wrist_change.paired_evaluation import ARMS as WRISTS, STEPS as WRIST_STEPS, asset_arm
from v121_adapter_interpolation import evaluation as interpolation
from v122_effective_video_merge import direct as effective

from .probe import BASE, read


TRAIN = BASE/'production'
PLAN = TRAIN/'plan.json'
ASSETS = SHARED/'assets/cosmos_visual_alignment/v123_action_protected_alignment'
ARMS = ('norm_only','action_protected')
TRIAL_ARMS = ('no_auxiliary','unconstrained',*ARMS)
TRAIN_BYTES = 325_000_000
EVAL_BYTES = 650_000_000


def verify_short():
    submitted=read(BASE/'optimizer_trial_submission.json')
    job=submitted['GPU_job']
    state,code=observe(job)
    if state in interpolation.LIVE:
        return None
    assert (state,code)==('COMPLETED','0:0'), (job,state,code)
    plan=BASE/'optimizer_trial_plan.json'
    trial=read(plan)
    assert sha(plan)==submitted['plan_sha256']
    source=BASE/f'TRIAL_{job}/completed.json'
    data=read(source)
    assert data['status']=='completed_matched_transient_optimizer_trial' and data['new_rollouts']==0
    assert data['plan_sha256']==trial['identity_sha256'] and tuple(data['results'])==TRIAL_ARMS
    locator=lambda point:(point['index'],point['sample'],point['episode_index'],point['task_index'])
    ref=read(data['initial']['path'])
    assert sha(data['initial']['path'])==data['initial']['sha256']
    windows=[locator(x) for x in ref['samples']]
    expected,numbers=None,{}
    for arm, result in data['results'].items():
        trace=Path(result['trace'])
        assert sha(trace)==result['trace_sha256']
        rows=[json.loads(line) for line in trace.read_text().splitlines()]
        assert len(rows)==result['updates']==trial['updates_per_arm']==64
        assert [r['index'] for r in rows]==list(range(5000,5064))
        support=[r['sample'] for r in rows]
        if expected is None:
            expected=support
        assert support==expected
        score=result['validation']
        assert sha(score['path'])==score['sha256']
        current=read(score['path'])
        assert [locator(x) for x in current['samples']]==windows
        assert math.isfinite(current['mean_action_loss']) and math.isfinite(current['mean_spatial_MSE'])
        numbers[arm]=dict(clean_action_FM=current['mean_action_loss'],clean_spatial_MSE=current['mean_spatial_MSE'],
                          projected_updates=sum(float(r['projection'] or 0)>0 for r in rows))
    assert numbers['action_protected']['projected_updates']>0 and numbers['norm_only']['projected_updates']==0
    return dict(path=str(source),sha256=sha(source),trial_plan_sha256=sha(plan),metrics=numbers)


def asset_root(arm):
    assert arm in ARMS
    return ASSETS/arm


def measure():
    """Account for each admitted chain before spending new storage."""
    root=uniform.reserve(uniform.checked_plan())
    fit=weighted.checked_plan()
    other=dict(weighted_fit=max(0,fit['reserve_bytes']-used_bytes(weighted.ASSETS)),
               weighted_eval=sum(max(0,EVAL_BYTES-used_bytes(asset_arm(step,arm))) for step in WRIST_STEPS for arm in WRISTS),
               v121=max(0,EVAL_BYTES-used_bytes(interpolation.OUTPUT)),
               v122=max(0,EVAL_BYTES-used_bytes(effective.OUTPUT)))
    ours={arm:dict(training=max(0,TRAIN_BYTES-used_bytes(asset_root(arm)/'training')),
                   evaluation=max(0,EVAL_BYTES-used_bytes(asset_root(arm)/'evaluation'))) for arm in ARMS}
    total=root['used_bytes']+root['anticipated_bytes']+sum(other.values())+sum(sum(x.values()) for x in ours.values())
    return dict(utc=now(),existing=root,additional_existing=other,ours=ours,
                projected_bytes=total,cap_bytes=interpolation.CAP,passed=total<=interpolation.CAP)


def freeze(qualification,capacity):
    assert capacity['passed'] and not PLAN.exists()
    source=spatial_plan()
    trial=read(BASE/'optimizer_trial_plan.json')
    assert sha(BASE/'optimizer_trial_plan.json')==qualification['trial_plan_sha256']
    _,protocol=interpolation.checked()
    p=dict(utc=now(),qual=qualification,admission=capacity,arms=list(ARMS),source_checkpoint=trial['checkpoint'],
           source_spatial_plan_sha256=source['identity_sha256'],start=5000,target=10000,
           save_steps=[7500,10000],checkpoint_limit_bytes=104_000_000,
           full_validation_indices=source['full_validation_indices'],short_validation_indices=source['quick_validation_indices'],
           clip_teacher_weight=trial['teacher_weight'],relative_norm_cap=trial['relative_norm_cap'],
           selected_from='minimum full142 clean action FM of 7500 and 10000',
           clean_only=True,real_future_only_targets=True,teacher_at_inference=False,
           eval=dict(protocol_sha256=protocol['identity_sha256'],ordered_case_ids=[r['case_id'] for r in protocol['cases']],
                     clean=20,Plus=120),
           sources={f:sha(BASE/f) for f in ('production.py','train_production.py','PRODUCTION_GPU.sbatch','update_trial.py',
                                          'projection.py','probe.py')})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    return p


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(BASE/f)==v for f,v in p['sources'].items())
    assert p['arms']==list(ARMS) and p['admission']['passed'] and p['clean_only']
    assert sha(p['qual']['path'])==p['qual']['sha256']
    assert sha(p['source_checkpoint']['path'])==p['source_checkpoint']['sha256']
    assert p['source_spatial_plan_sha256']==spatial_plan()['identity_sha256']
    return p


def verify_result(arm, job, plan):
    path=TRAIN/f'GPU_{job}'/'completed.json'
    r=read(path)
    assert r['status']=='retained_full_clean_updates' and r['plan_sha256']==plan['identity_sha256']
    assert r['arm']==arm and r['step']==plan['target'] and r['teacher_removed_action_exact']
    assert r['start']==plan['start'] and r['retained_new_updates']==plan['target']-plan['start']
    assert sha(r['updates_trace'])==r['updates_trace_sha256']
    for cp in r['checkpoints']:
        assert cp['optimizer_RNG_restore_exact'] and sha(cp['receipt']['path'])==cp['receipt']['sha256']
    assert [point['step'] for point in r['checkpoints']]==plan['save_steps']
    for point in r['validation']:
        assert sha(point['path'])==point['sha256']
    selected=min(r['checkpoints'],key=lambda q:(q['validation']['mean_action_loss'],q['step']))
    assert selected==r['selected']
    write(TRAIN/f'{arm}_verified.json',dict(utc=now(),result=str(path),result_sha256=sha(path),
          arm=arm,selected=selected,train_updates=r['retained_new_updates'],plan_sha256=plan['identity_sha256']))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    TRAIN.mkdir(exist_ok=True)
    path=TRAIN/'dispatch.json'
    with (TRAIN/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r=read(path) if path.is_file() else dict(runs={})

        def update(status):
            r.update(utc=now(),status=status,CPU_job=os.environ['SLURM_JOB_ID'])
            write(path,r)

        ends=time.monotonic()+51_000
        while not PLAN.is_file() and time.monotonic()<ends:
            qualified=verify_short()
            if qualified is None:
                update('waiting_actual_short_trial')
                time.sleep(30)
                continue
            write(TRAIN/'qualification_verified.json',qualified)
            update('measuring_shared_reservations')
            with storage_snapshot_lock():
                capacity=measure()
                write(TRAIN/'capacity.json',capacity)
                if capacity['passed']:
                    freeze(qualified,capacity)
            if not capacity['passed']:
                update('shared_storage_capacity_not_admitted')
                return
        plan=checked()
        while time.monotonic()<ends:
            for arm in ARMS:
                output=TRAIN/f'{arm}_verified.json'
                if output.is_file():
                    continue
                prior=r['runs'].get(arm)
                if prior:
                    state,code=observe(prior['job'])
                    prior.update(slurm_state=state,exit_code=code)
                    if (state,code)==('COMPLETED','0:0'):
                        verify_result(arm,prior['job'],plan)
                        update('retained_training_verified')
                    elif state not in interpolation.LIVE:
                        prior['needs_review']=True
                else:
                    job=submit(['--time-min=03:30:00',str(BASE/'PRODUCTION_GPU.sbatch'),arm])
                    if job:
                        r['runs'][arm]=dict(job=job)
                        update('retained_training_submitted')
            if all((TRAIN/f'{arm}_verified.json').is_file() for arm in ARMS):
                update('both_retained_checkpoints_verified')
                return
            update('watching_retained_clean_runs')
            time.sleep(30)
        update('controller_ending_keep_jobs')


if __name__=='__main__':
    a=ArgumentParser()
    a.parse_args()
    dispatch()
