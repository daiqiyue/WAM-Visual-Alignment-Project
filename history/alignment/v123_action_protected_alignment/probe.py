"""Measure gradient conflict on locked clean windows at actual matched checkpoints."""

from argparse import ArgumentParser
from collections import defaultdict
import math
import os
from pathlib import Path
import random
import re
from statistics import median

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import decompress, stream_sha
from v114_dino_spatial_relation.audit_adapter_drift import read
from v114_dino_spatial_relation.runtime import Runtime
from v114_dino_spatial_relation.production import BASE as SPATIAL, checked_plan as spatial_plan
from v121_adapter_interpolation.screen import checked as merge_plan, install

from .projection import inner, protected, report


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
VIDEO = 'backbone_interface.extractor.transformer.'


def numeric_check():
    action = (torch.tensor([1.,1.]),)
    teacher = (torch.tensor([4.,-1.]),)
    metric = (torch.tensor([1.,9.]),)
    assert float((action[0]*teacher[0]).sum()) > 0 and inner(action,teacher,metric) < 0
    projected, sample = protected(action,teacher,metric,0.25)
    assert sample['projection'] == .5 and sample['scale']<1
    assert abs(inner(action,projected,metric))<1e-6 and sample['guarded_squared'] <= 0.625001
    same, record = protected(action,tuple(.1*g for g in action),metric,0.25)
    assert record['projection']==0. and record['scale']==1.
    assert torch.equal(same[0],.1*action[0])
    null,_ = protected(tuple(torch.zeros_like(x) for x in action),teacher,metric,0.25)
    assert not bool(null[0].any())
    return dict(adam_weighted_conflict_detected=True,orthogonality_and_cap=True,
                positive_small_direction_unchanged=True,no_action_gradient_no_alignment_update=True)


def freeze():
    assert not PLAN.exists()
    tests = numeric_check()
    spatial, interpolation = spatial_plan(),merge_plan()
    run = SPATIAL/'RUN_7186688'
    baseline_path = Path(spatial['baseline_result'])
    baseline = read(baseline_path)
    calibration = read(run/'calibration.json')
    assert [r['index'] for r in calibration['windows']]==spatial['calibration_indices']
    inputs = [baseline_path,run/'calibration.json',run/'milestone_10000_receipt.json',
              SPATIAL/'production_plan.json',ROOT/'alignment/v121_adapter_interpolation/plan.json']
    points = {}
    for arm, stored in interpolation['endpoints'].items():
        points[f'{arm}_05000'] = dict(step=5000,checkpoint=stored['checkpoint'])
    native = next(row for row in baseline['checkpoints'] if row['step']==10000 and row['role']=='milestone')
    aligned = read(run/'milestone_10000_receipt.json')
    assert aligned['step']==10000 and aligned['parameters_optimizer_RNG_exact']
    points.update(native_10000=dict(step=10000,checkpoint=native['receipt']),
                  spatial_10000=dict(step=10000,checkpoint=aligned['receipt']))
    p = dict(utc=now(),endpoints=points,initial_parameters_sha256=spatial['initial_parameters_sha256'],
             windows=[{k:r[k] for k in ('index','sample')} for r in calibration['windows']],
             sources={str(f):sha(f) for f in inputs+[BASE/'probe.py',BASE/'projection.py',BASE/'PROBE_GPU.sbatch']},
             teacher_weight=calibration['weight'],relative_norm_cap=0.25,tests=tests,
             scope='Existing 20 clean LIBERO-10 train calibration windows, no optimization or Plus data')
    p['identity_sha256'] = digest(p)
    write(PLAN,p)
    return p


def checked():
    p = read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==value for path,value in p['sources'].items())
    assert numeric_check()==p['tests'] and len(p['windows'])==20
    assert spatial_plan()['initial_parameters_sha256']==p['initial_parameters_sha256']
    return p


def read_checkpoint(endpoint):
    r = endpoint['checkpoint']
    f = Path(r['path'])
    assert f.stat().st_size==r['bytes'] and sha(f)==r['sha256']
    with f.open('rb') as file:
        stream = decompress(file)
    assert stream.getbuffer().nbytes==r['uncompressed_bytes'] and stream_sha(stream)==r['uncompressed_sha256']
    cp = torch.load(stream,map_location='cpu',weights_only=False)
    assert cp['step']==endpoint['step'] and cp['coverage']['split']=='train'
    assert cp['exact_training_resume_available'] and len(cp['parameters'])==336
    opt = cp['optimizer']
    by_name = {}
    for group,names in zip(opt['param_groups'],cp['optimizer_parameter_names'],strict=True):
        beta2,eps = group['betas'][1],group['eps']
        for index,name in zip(group['params'],names,strict=True):
            assert name in cp['parameters'] and name not in by_name
            if name.startswith(VIDEO):
                s = opt['state'][index]
                moment = s['exp_avg_sq']
                epoch = int(s['step'])
                assert 0 < epoch <= endpoint['step'] and moment.shape==cp['parameters'][name].shape
                assert torch.isfinite(moment).all() and bool((moment>=0).all())
                by_name[name] = ((moment/(1-beta2**epoch)).sqrt()+eps).reciprocal()
    assert by_name.keys()=={n for n in cp['parameters'] if n.startswith(VIDEO)}
    return cp['parameters'],by_name


def gradients(rt, data, spec, parameters, weight):
    i = spec['index']
    item = data.get(i)
    assert item['split']=='train' and item['key']==spec['sample'] and item['future_valid'].all()
    rt.train_mode()
    targets = rt.teacher.targets(item,data)
    features, mapping = rt.action_conditioning_pass(item['current'],100000+i)
    assert not mapping['GT_future_in_condition'] and features[17].shape[1:]==(784,2048)
    torch.manual_seed(500000+i)
    torch.cuda.manual_seed_all(500000+i)
    action = rt.action_loss(rt.memories(features,item['current']),item)
    aux = rt.auxiliary(features,targets)
    # Reduce both gradients before allocating the separate video loss graph.
    a = torch.autograd.grad(action,parameters,allow_unused=True,retain_graph=True)
    d = torch.autograd.grad(weight*aux,parameters,allow_unused=True)
    values = dict(action_FM=float(action.detach()),spatial_MSE=float(aux.detach()))
    del features,targets,action,aux
    video = rt.video_training_pass(item['current'],item['future_rgb'],110000+i)
    v = torch.autograd.grad(video,parameters,allow_unused=True)
    values['video_FM'] = float(video.detach())
    assert all(math.isfinite(x) for x in values.values())
    assert not any(p.grad is not None for p in parameters)
    return values,tuple(tuple(torch.zeros_like(p) if g is None else g for p,g in zip(parameters,gset,strict=True))
                        for gset in (a,v,d))


def run():
    device = allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = Runtime(out/'runtime','spatial')
    assert fingerprint(rt.model)==p['initial_parameters_sha256']
    assert all(not value.requires_grad for value in rt.teacher.model.parameters())
    data = Windows('train')
    names,params = zip(*[(name,par) for name,par in rt.model.named_parameters() if name.startswith(VIDEO) and par.requires_grad])
    assert len(names)==224
    groups = defaultdict(list)
    for j,name in enumerate(names):
        layer = int(re.search(r'transformer_blocks\.(\d+)',name)[1])
        groups[str(layer)].append(j)
        if layer<=17:
            groups['0_to_17'].append(j)
    adam_report = {}
    for label,endpoint in p['endpoints'].items():
        weights,metrics = read_checkpoint(endpoint)
        install(rt,weights,weights,0)
        before = fingerprint(rt.model)
        diagonal = tuple(metrics[n].cuda() for n in names)
        identity = tuple(torch.ones_like(d) for d in diagonal)
        rows = []
        for window in p['windows']:
            vals, grads = gradients(rt,data,window,params,p['teacher_weight'])
            per_group = {}
            for name,indices in groups.items():
                select = lambda xs: tuple(xs[j] for j in indices)
                selected = [select(s) for s in grads]
                per_group[name] = {key:report(*selected,select(metric),p['relative_norm_cap'])
                                   for key,metric in (('raw',identity),('adam_diagonal',diagonal))}
            rows.append(dict(window=window,losses=vals,groups=per_group))
        assert before==fingerprint(rt.model)
        adam = [r['groups']['0_to_17']['adam_diagonal'] for r in rows]
        raw = [r['groups']['0_to_17']['raw'] for r in rows]
        summary = dict(adam_conflicts=sum(r['teacher_action_conflict'] for r in adam),
                       raw_conflicts=sum(r['teacher_action_conflict'] for r in raw),windows=len(rows),
                       median_adam_cosine=median(r['metric_cosine'] for r in adam if r['metric_cosine'] is not None),
                       median_teacher_to_action_norm=median(r['teacher_to_action_metric_norm'] for r in adam),
                       median_retained_norm_fraction=median(r['alignment_direction_retained_fraction'] for r in adam))
        adam_report[label] = dict(summary=summary,rows=rows,unchanged_parameter_fingerprint=before)
        write(out/'progress.json',dict(utc=now(),results=adam_report,new_training_updates=0,new_rollouts=0))
        print('GRADIENT_CONFLICT',label,summary,flush=True)
    write(out/'completed.json',dict(utc=now(),status='actual_clean_train_gradients_measured_without_updates',
          GPU_job=job,node=device['NodeList'],plan_sha256=p['identity_sha256'],new_training_updates=0,
          new_rollouts=0,results=adam_report,
          scope='Frozen Adam diagonal first-order direction. This does not predict exact AdamW momentum or OOD gains.'))


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--freeze',action='store_true')
    freeze() if a.parse_args().freeze else run()
