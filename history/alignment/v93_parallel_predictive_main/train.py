"""Three independent C0 lineages, fixed5000 updates, no simulator/evaluation."""
import argparse
import json
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from v33.common import ROOT,SHARED,write,sha,digest,now,allocation
from v34 import safe_storage
from v34.verify_training import same_values
from v6.data import Windows
from v6.checkpoint import rng
from v67_arps.update import update
from v67_arps.utils import fingerprint,snapshot
from v83_policy_head_integration.checkpoint import named_trainables
from v84_head_fit.checkpoint import cpu_copy,load as load_raw
from v90_parallel_predictive_policy.runtime import Runtime,optimizer
from v92_checkpoint_io.checkpoint import save,load
from .validation import validate

BASE=ROOT/'alignment/v93_parallel_predictive_main'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v93_parallel_predictive_main'


def state(runtime,opt):
    return dict(parameters={n:q.detach().cpu().clone() for n,q in named_trainables(runtime).items()},
        optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(rng()))


def verify_prefix(rt,opt,qualification,p):
    original=torch.load(qualification['checkpoint']['path'],map_location='cpu',weights_only=False)
    actual=state(rt,opt)
    assert same_values(actual['parameters'],original['parameters'])
    assert same_values(actual['optimizer'],original['optimizer'])
    assert same_values(actual['rng'],original['rng'])
    del actual,original
    # Exercise the real existing checkpoint loader into a new Runtime after
    # deliberately corrupting one value. This is not reuse of another method.
    before=fingerprint(rt.model)
    with torch.no_grad():rt.model.action_model.reader.branches[0].output.weight.add_(.01)
    assert fingerprint(rt.model)!=before
    qp=json.loads((ROOT/p['qualification_plan']).read_text())
    load_raw(qualification['checkpoint']['path'],rt,qp,opt)
    assert fingerprint(rt.model)==before
    return dict(status='passed',fresh_process_first16_parameter_optimizer_RNG_exact=True,
                real_step16_checkpoint_load_into_new_Runtime=True,
                original_qualification_checkpoint=qualification['checkpoint']['path'],
                no_extra_optimizer_steps=True)


def roundtrip(receipt,rt,opt,p,full):
    expected=state(rt,opt) if full else dict(fingerprint=fingerprint(rt.model))
    before=rt.predict_action(p['_validation_current'],81)
    with torch.no_grad():rt.model.action_model.reader.branches[0].output.weight.add_(.01)
    if full:
        first=next(iter(opt.state.values()))
        first['exp_avg'].add_(.01)
        torch.rand(3,device='cuda')
    loaded=load(receipt,rt,{k:v for k,v in p.items() if k!='_validation_current'},opt if full else None)
    if full:assert same_values(expected,state(rt,opt))
    else:assert expected['fingerprint']==fingerprint(rt.model)
    after=rt.predict_action(p['_validation_current'],81)
    assert np.array_equal(before,after)
    return dict(passed=True,step=loaded['step'],parameters_exact=True,physical_actions_exact=True,
                optimizer_RNG_exact=full,optimizer_was_saved=full)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['none','current','future'],required=True)
    arm=parser.parse_args().arm
    resources=allocation();torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    proof=json.loads((ROOT/p['qualification_completed']).read_text())
    assert proof['status']=='completed_all3_bounded16_GPU_CPU_verified'
    qualification=next(r for r in proof['results'] if r['arm']==arm)
    assert sha(qualification['checkpoint']['path'])==qualification['checkpoint']['sha256']
    safe_storage.BASE=BASE
    capacity=safe_storage.storage_check(p['new_training_and_evaluation_reservation_bytes'])
    out=ASSETS/arm/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    snapshot(out,p)
    write(BASE/(arm+'_status.json'),dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],step=0,phase='fresh_C0_loading'))
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=Runtime(out/'runtime',arm,0,inference=False)
    assert fingerprint(rt.model)==qualification['common_initial_trainables_sha256']
    opt=optimizer(rt);train,val=Windows('train'),Windows('validation')
    assert not {r['episode_index'] for r in train.episodes}&{r['episode_index'] for r in val.episodes}
    initial=validate(rt,val,p['full_validation_indices']);write(out/'validation_full_00000.json',initial)
    golden_path=Path(qualification['checkpoint']['path']).parent/'updates.jsonl'
    golden=[json.loads(row) for row in golden_path.read_text().splitlines()]
    assert len(golden)==16
    checkpoints=[];validations=[dict(step=0,scope='full142',mean_action_loss=initial['mean_action_loss'],mean_representation_loss=initial['mean_representation_loss'])]
    prefix=None;started=time.perf_counter()
    for index in range(p['updates']):
        row=update(rt,train,train.get(index),index,opt,p['alignment_weight'],diagnostic=False)
        if index<16:
            for key in ['sample','action_loss','representation_loss','video_loss','grad_norm']:
                assert row[key]==golden[index][key],(arm,index,key,row[key],golden[index][key])
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        step=index+1
        if step==16:
            prefix=verify_prefix(rt,opt,qualification,p);write(out/'cold_prefix16_verified.json',prefix)
        if step%100==0 or step==16:
            write(BASE/(arm+'_status.json'),dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],step=step,elapsed_training_seconds=time.perf_counter()-started,coverage=train.coverage_report()))
            print('PROGRESS',arm,step,row['action_loss'],row['representation_loss'],flush=True)
        if step in p['full_validation_steps'] or step in p['short_validation_steps']:
            full=step in p['full_validation_steps']
            measured=validate(rt,val,p['full_validation_indices'] if full else p['short_validation_indices'])
            scope='full' if full else 'short'
            write(out/(f'validation_{scope}_{step:05d}.json'),measured)
            validations.append(dict(step=step,scope='full142' if full else 'short20',
                mean_action_loss=measured['mean_action_loss'],mean_representation_loss=measured['mean_representation_loss']))
            if full and measured['mean_action_loss']>p['maximum_validation_degradation_ratio']*initial['mean_action_loss']:
                write(out/'stopped_validation_guard.json',dict(step=step,actual=measured['mean_action_loss'],initial=initial['mean_action_loss'],reason='predeclared10xcleanFMguard; no OOD used'))
                raise RuntimeError('Clean validation FM exceeded the predeclared degradation guard')
        if step in p['save_steps']:
            # Only one file is written at each immutable step. Reservation
            # covers ALL pending training outputs plus later fixed videos.
            safe_storage.storage_check(p['maximum_one_checkpoint_bytes']*3)
            full=step==p['updates']
            receipt=save(out/f'checkpoint_{step:05d}.pt.gz',rt,opt,step,train.coverage_report(),p,include_optimizer=full)
            pp=dict(p,_validation_current=val.get(0)['current'])
            restored=roundtrip(receipt,rt,opt,pp,full)
            checkpoints.append(dict(step=step,receipt=receipt,roundtrip=restored))
            write(out/f'checkpoint_{step:05d}_receipt.json',checkpoints[-1])
    coverage=train.coverage_report()
    assert coverage['unique_episodes']==308
    assert prefix is not None
    result=dict(status='completed_fixed5000_full_clean_data',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],GPU=torch.cuda.get_device_name(),
        resources=resources,arm=arm,plan_sha256=p['identity_sha256'],updates=p['updates'],
        common_initial_trainables_sha256=qualification['common_initial_trainables_sha256'],cold_prefix16=prefix,
        checkpoints=checkpoints,validation_points=validations,coverage=coverage,new_rollouts=0,
        teacher_cost=rt.teacher.cost() if rt.teacher is not None else dict(actual_encoded_training_clips=0),
        validation_only_teacher_cost=rt.validation_teacher.cost() if hasattr(rt,'validation_teacher') else None,
        capacity_at_start=capacity,selected_evaluation_step=5000,
        early1000_checkpoint='Inference/analysis only, no optimizer; never silently resume training from it',
        new_method_control_or_OOD_benefit='unmeasured')
    write(out/'completed.json',result)
    write(BASE/(arm+'_completed.json'),dict(status=result['status'],result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    write(BASE/(arm+'_status.json'),dict(status='GPU_completed_CPU_pending',GPU_job=os.environ['SLURM_JOB_ID'],step=p['updates']))
    print('FIXED5000_COMPLETE',arm,flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),dict(status='failed',traceback=traceback.format_exc()))
        raise
