"""Continue the same spatial checkpoint with one of the qualified update rules."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, now, sha, write
from v34.evaluation_claim import claim
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v107_action_key_main.common import assert_training_allowed
from v107_action_key_main.helpers import restore_coverage
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v114_dino_spatial_relation.production import checked_plan as spatial_plan
from v114_dino_spatial_relation.train import validate
from v121_adapter_interpolation.screen import checked as interpolation_plan

from .probe import Runtime, VIDEO, read
from .production import ARMS, TRAIN, asset_root, checked, measure
from .update_trial import update


def verify_saved(output, plan, arm, rt, opt, train, current, point, job):
    step=point['step']
    with storage_snapshot_lock():
        capacity=measure()
        assert capacity['passed'] and capacity['ours'][arm]['training']>=plan['checkpoint_limit_bytes']
        path = asset_root(arm)/'training'/f'GPU_{job}'/f'step_{step:05d}.pt.gz'
        receipt=save(path,rt,opt,step,train.coverage_report(),plan,include_optimizer=True)
        assert receipt['bytes']<=plan['checkpoint_limit_bytes']
    prior=state(rt,opt)
    predicted=rt.predict_action(current,81)
    with torch.no_grad():
        next(t for t in rt.model.parameters() if t.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3,device='cuda')
    load(receipt,rt,plan,opt)
    assert same_values(prior,state(rt,opt))
    assert np.array_equal(predicted,rt.predict_action(current,81))
    output_record = dict(step=step,receipt=receipt,parameter_sha256=fingerprint(rt.model),validation=point,
                         optimizer_RNG_restore_exact=True,action_restore_exact=True,capacity=capacity)
    write(output/f'checkpoint_{step:05d}.json',output_record)
    return output_record


def fit(arm, plan, device):
    job=os.environ['SLURM_JOB_ID']
    out=TRAIN/f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = Runtime(out/'runtime','spatial')
    spatial=spatial_plan()
    opt=optimizer(rt)
    data,val=Windows('train'),Windows('validation')
    anchor=read(plan['source_checkpoint']['path'])
    restored=load(anchor['receipt'],rt,spatial,opt)
    assert restored['step']==plan['start'] and fingerprint(rt.model)==anchor['parameter_sha256']
    restore_coverage(data,restored['coverage'])
    del restored
    initial=validate(rt,val,plan['full_validation_indices'],out,plan['start'],'full')
    native=interpolation_plan()['endpoints']['spatial']
    assert sha(native['validation_path'])==native['validation_sha256']
    expected=read(native['validation_path'])['samples']
    actual=read(initial['path'])['samples']
    key=lambda entry:(entry['index'],entry['sample'],entry['episode_index'])
    assert [key(a) for a in actual]==[key(a) for a in expected]
    assert np.allclose([a['action_FM'] for a in actual],[a['action_FM'] for a in expected],rtol=2e-3,atol=1e-5)
    names,parameters=zip(*[(n,t) for n,t in rt.model.named_parameters() if t.requires_grad])
    shared=tuple(j for j,n in enumerate(names) if n.startswith(VIDEO) and int(re.search(r'transformer_blocks\.(\d+)',n)[1])<=17)
    assert len(parameters)==336 and len(shared)==144
    current=val.get(0)['current']
    validation,checkpoints=[initial],[]
    trace=out/'updates.jsonl'
    with trace.open('x',buffering=1) as f:
        for index in range(plan['start'],plan['target']):
            tick=time.monotonic()
            point=update(rt,data,index,opt,arm,parameters,shared,plan['clip_teacher_weight'],plan['relative_norm_cap'])
            step=index+1
            f.write(json.dumps(dict(point,seconds=time.monotonic()-tick))+'\n')
            if step==plan['start']+1 or step%100==0:
                write(out/'progress.json',dict(utc=now(),arm=arm,step=step,plan_sha256=plan['identity_sha256']))
                print('RETAINED_PROTECTED_UPDATE',arm,step,point['action_FM'],point['alignment_MSE'],flush=True)
            if step in plan['save_steps']:
                result=validate(rt,val,plan['full_validation_indices'],out,step,'full')
                validation.append(result)
                checkpoints.append(verify_saved(out,plan,arm,rt,opt,data,current,result,job))
            elif step%1000==0:
                validation.append(validate(rt,val,plan['short_validation_indices'],out,step,'short'))
    before=rt.predict_action(current,81)
    rt.teacher=None
    assert np.array_equal(before,rt.predict_action(current,81))
    selected=min(checkpoints,key=lambda q:(q['validation']['mean_action_loss'],q['step']))
    record=dict(utc=now(),status='retained_full_clean_updates',GPU_job=job,node=device['NodeList'],arm=arm,
        plan_sha256=plan['identity_sha256'],step=plan['target'],start=plan['start'],retained_new_updates=plan['target']-plan['start'],
        teacher_removed_action_exact=True,checkpoints=checkpoints,selected=selected,validation=validation,
        updates_trace=str(trace),updates_trace_sha256=sha(trace),coverage=data.coverage_report(),new_rollouts=0)
    write(out/'completed.json',record)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('arm',choices=ARMS)
    args=parser.parse_args()
    device=allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    with claim(TRAIN,args.arm,0):
        fit(args.arm,checked(),device)
