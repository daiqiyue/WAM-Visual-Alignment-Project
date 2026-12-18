"""Short matched optimizer trial before reserving a production training run."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.runtime import optimizer
from v114_dino_spatial_relation.production import BASE as SPATIAL, checked_plan as spatial_plan
from v114_dino_spatial_relation.rng_isolation import isolated_rng
from v114_dino_spatial_relation.train import validate

from .probe import BASE, VIDEO, Runtime, read
from .projection import inner, protected


PLAN = BASE/'optimizer_trial_plan.json'
ARMS = ('no_auxiliary','unconstrained','norm_only','action_protected')


def freeze():
    assert not PLAN.exists()
    training = spatial_plan()
    probe = read(BASE/'plan.json')
    source = SPATIAL/'RUN_7186688/milestone_05000_receipt.json'
    receipt = read(source)
    assert receipt['step']==5000 and receipt['parameters_optimizer_RNG_exact']
    assert receipt['receipt']==probe['endpoints']['spatial_05000']['checkpoint']
    p = dict(utc=now(),checkpoint=dict(path=str(source),sha256=sha(source)),arms=list(ARMS),
             updates_per_arm=64,training_start=5000,clean_training_only=True,Plus_uses=0,
             validation=list(training['quick_validation_indices']),relative_norm_cap=probe['relative_norm_cap'],
             teacher_weight=probe['teacher_weight'],dataset_and_training_plan_sha256=training['identity_sha256'],
             sources={f:sha(BASE/f) for f in ('update_trial.py','TRIAL_GPU.sbatch','projection.py','probe.py')})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    return p


def diagonal(opt, group):
    beta2,eps = opt.param_groups[0]['betas'][1],opt.param_groups[0]['eps']
    out = []
    for par in group:
        moments = opt.state[par]
        value = moments['exp_avg_sq']
        iterations = int(moments['step'])
        assert iterations>0 and value.shape==par.shape
        out.append(((value/(1-beta2**iterations)).sqrt()+eps).reciprocal())
    return tuple(out)


def combine(arm, action, target, metric, cap):
    if arm=='action_protected':
        guarded, details = protected(action,target,metric,cap)
        return guarded,details['scale'],details['projection']
    if arm=='norm_only':
        action_norm, teacher_norm = math.sqrt(inner(action,action,metric)), math.sqrt(inner(target,target,metric))
        scale = min(1.,cap*action_norm/teacher_norm) if teacher_norm else 1.
        return tuple(scale*g for g in target),scale,0.
    return target,1.,0.


def update(rt, data, index, opt, arm, parameters, shared, weight, cap):
    item = data.get(index)
    assert item['split']=='train'
    opt.zero_grad(set_to_none=True)
    rt.train_mode()
    active_aux = arm!='no_auxiliary'
    with isolated_rng():
        targets = rt.teacher.targets(item,data) if active_aux else None
    features, mapping = rt.action_conditioning_pass(item['current'],100000+index)
    assert not mapping['GT_future_in_condition']
    torch.manual_seed(500000+index)
    torch.cuda.manual_seed_all(500000+index)
    action = rt.action_loss(rt.memories(features,item['current']),item)
    teacher = rt.auxiliary(features,targets) if active_aux else None
    a = torch.autograd.grad(action,parameters,allow_unused=True,retain_graph=active_aux)
    scale = projection = None
    directions = {}
    if active_aux:
        aux = torch.autograd.grad(weight*teacher,tuple(parameters[j] for j in shared),allow_unused=True)
        targets = tuple(torch.zeros_like(parameters[j]) if t is None else t for j,t in zip(shared,aux,strict=True))
        action_grads = tuple(torch.zeros_like(parameters[j]) if a[j] is None else a[j] for j in shared)
        projected,scale,projection = combine(arm,action_grads,targets,
                                        diagonal(opt,tuple(parameters[j] for j in shared)),cap)
        directions = dict(zip(shared,projected,strict=True))
    values = dict(index=index,sample=item['key'],action_FM=float(action.detach()),
                  alignment_MSE=float(teacher.detach()) if teacher is not None else None,
                  scale=scale,projection=projection)
    del features,action,teacher
    video = rt.video_training_pass(item['current'],item['future_rgb'],110000+index) if item['future_valid'].all() else None
    if video is not None:
        video.backward()
    with torch.no_grad():
        for j, par in enumerate(parameters):
            for grad in (a[j],directions.get(j)):
                if grad is not None:
                    par.grad = grad.clone() if par.grad is None else par.grad.add_(grad)
    values['video_FM'] = float(video.detach()) if video is not None else None
    norm = torch.nn.utils.clip_grad_norm_(parameters,1.)
    assert torch.isfinite(norm) and math.isfinite(values['action_FM'])
    opt.step()
    values['gradient_norm'] = float(norm)
    return values


def run():
    dev=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p, source = read(PLAN),spatial_plan()
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(BASE/f)==value for f,value in p['sources'].items())
    assert p['dataset_and_training_plan_sha256']==source['identity_sha256'] and p['arms']==list(ARMS)
    path=Path(p['checkpoint']['path'])
    assert sha(path)==p['checkpoint']['sha256']
    receipt=read(path)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'TRIAL_{job}'
    out.mkdir()
    rt=Runtime(out/'runtime','spatial')
    assert fingerprint(rt.model)==source['initial_parameters_sha256']
    train,val=Windows('train'),Windows('validation')
    names,parameters=zip(*[(n,t) for n,t in rt.model.named_parameters() if t.requires_grad])
    shared=tuple(j for j,n in enumerate(names) if n.startswith(VIDEO) and int(re.search(r'transformer_blocks\.(\d+)',n)[1])<=17)
    assert len(parameters)==336 and len(shared)==144
    results={}
    initial=None
    for arm in ARMS:
        opt=optimizer(rt)
        recovered=load(receipt['receipt'],rt,source,opt)
        assert recovered['step']==5000 and fingerprint(rt.model)==receipt['parameter_sha256']
        del recovered
        branch=out/arm
        branch.mkdir()
        if initial is None:
            initial=validate(rt,val,p['validation'],branch,0,'short')
        trace=branch/'updates.jsonl'
        for index in range(p['training_start'],p['training_start']+p['updates_per_arm']):
            point=update(rt,train,index,opt,arm,parameters,shared,p['teacher_weight'],p['relative_norm_cap'])
            with trace.open('a') as f:f.write(json.dumps(point)+'\n')
        results[arm]=dict(validation=validate(rt,val,p['validation'],branch,p['updates_per_arm'],'short'),
                          updates=p['updates_per_arm'],trace=str(trace),trace_sha256=sha(trace))
        write(out/'progress.json',dict(utc=now(),initial=initial,results=results,retained_training_updates=0))
        print('TRIAL_VALIDATION',arm,results[arm]['validation'],flush=True)
    write(out/'completed.json',dict(utc=now(),status='completed_matched_transient_optimizer_trial',GPU_job=job,
          node=dev['NodeList'],plan_sha256=p['identity_sha256'],initial=initial,results=results,
          transient_updates=4*p['updates_per_arm'],retained_training_updates=0,new_rollouts=0))


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--freeze',action='store_true')
    freeze() if a.parse_args().freeze else run()
