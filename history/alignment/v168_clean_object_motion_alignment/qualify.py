"""Align the real first action memory to verified clean object displacement."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v128_clean_motion_prior.retrieval import pose
from v154_wrist_metric_correspondence import qualify as recovery
from v157_clean_carried_regions.probe import assert_reader
from v159_carried_region_alignment.qualify import actor
from v166_clean_object_motion_readout import probe


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
HISTORICAL=ROOT/'alignment/v154_wrist_metric_correspondence/native_schedule.json'
START,STEPS=5000,512
ARMS=('matched_native','object_motion')


def read(p):
    return json.loads(Path(p).read_bytes())


def pool(memory,projection):
    assert memory.shape==(1,784,2048)
    fields=memory.reshape(2,14,28,2048)[0].float().reshape(14,2,14,2048).permute(1,3,0,2)
    return (F.layer_norm(F.avg_pool2d(fields,7).permute(0,2,3,1),(2048,))@projection).flatten()


def assert_current(gradient):
    fields=gradient.reshape(2,14,28,2048)
    assert not bool(fields[1].any()) and bool(fields[0,:,:14].any()) and bool(fields[0,:,14:].any())


def tests():
    gen=torch.Generator().manual_seed(168)
    x=torch.randn((1,784,2048),generator=gen,requires_grad=True)
    z=torch.randn((2048,32),generator=gen)
    y=pool(x,z); assert y.shape==(256,)
    y.square().sum().backward();assert_current(x.grad)
    assert not z.requires_grad
    return dict(two_view_pooled_output=True,future_direct_gradient_exact_zero=True,projection_frozen=True)


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    historical=read(HISTORICAL); motion=read(probe.PLAN); proof_path=probe.BASE/'verified.json'; proof=read(proof_path)
    assert historical['training_clean_only'] and motion['original_clean_only'] and proof['training_updates']==proof['scored_rollouts']==0
    evidence=probe.BASE/f"GPU_{proof['job']}"/'completed.json'
    assert sha(evidence)==proof['source'] and read(evidence)['plan']==motion['identity_sha256']
    metrics=proof['metrics']['all'];assert metrics['first_reader_current']['moving_error_m']<metrics['pose_task']['moving_error_m']
    runs=defaultdict(list)
    for row in motion['rows']['train']:
        assert row['window']['split']=='train'
        runs[row['window']['episode_index']].append(row)
    demos=sorted(runs,key=lambda ep:digest([168,ep]))
    for ep in demos:runs[ep].sort(key=lambda r:digest([168,r['object'],r['window']]))
    schedule=[];j=0
    for i,base in enumerate(historical['rows']):
        entry=dict(base,label=None)
        if i%4==3:
            ep=demos[j%len(demos)]; samples=runs[ep]
            entry['label']=samples[(j//len(demos))%len(samples)];j+=1
        schedule.append(entry)
    assert len(schedule)==5000 and len({r['window']['episode_index'] for r in schedule})==308
    assert len({r['label']['window']['episode_index'] for r in schedule[:STEPS] if r['label']})==len(demos)
    assert set((r['label']['object'],r['label']['window']['episode_index'],r['label']['window']['frame']) for r in schedule if r['label']) == {
        (r['object'],r['window']['episode_index'],r['window']['frame']) for r in motion['rows']['train']}
    files=(Path(__file__),HISTORICAL,probe.PLAN,evidence,proof_path,BASE/'QUALIFY_GPU.sbatch',BASE/'audit.py')
    p=dict(utc=now(),base_5k_sha256=historical['initial_native_5k_sha256'],validation=native_plan()['validation_indices'],
           motion_plan=str(probe.PLAN),expected_frozen_result=str(evidence),schedule=schedule,short_updates=STEPS,
           auxiliary_weight_rule='0.15 times median ratio of clean action-memory and motion gradient norms',
           qualification='mean held moving displacement error lower than the matched arm; still and both action MAEs within 1.05 of matched',
           tests=tests(),original_clean_only=True,sources={str(f):sha(f) for f in files})
    p['identity_sha256']=digest(p);write(PLAN,p)
    print(len(demos),j,flush=True)


def current(rt,item,seed):
    hidden,meta=rt.action_conditioning_pass(item['current'],seed)
    assert meta['camera_order']==['external','wrist'] and not meta['GT_future_in_condition']
    return rt.memories(hidden,item['current'])[0]


def design(state,row,names):
    return np.r_[pose(state[None])[0],np.eye(10)[row['window']['task_index']],np.eye(len(names))[names.index(row['object'])]]


def truth(state,row):
    return Rotation.from_rotvec(state[3:6]).inv().apply(row['world_delta'])


def seed(row):
    w=row['window'];return 166000+10000*w['episode_index']+w['frame']


@torch.no_grad()
def fit_head(rt,rows,names,projection):
    data=Windows('train'); inputs=[];targets=[]; cache={}
    rt.model.eval()
    for row in rows:
        key=seed(row)
        if key not in cache:
            item=data.at(row['window']);memory=current(rt,item,key)
            if not cache:assert_reader(rt,item,key,memory)
            cache[key]=(item['current'].proprio.copy(),pool(memory,projection).cpu().numpy())
        state,feat=cache[key]
        inputs.append(np.r_[design(state,row,names),feat]); targets.append(truth(state,row))
    x,y=np.stack(inputs),np.stack(targets); center=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.015)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale)); n,d=z.shape
    penalty=np.eye(d)*.08;penalty[0,0]=0.
    weights=np.linalg.solve(z.T@z/n+penalty,z.T@y/n)
    return tuple(torch.tensor(v,dtype=torch.float32,device='cuda') for v in (center,scale,weights))


def prediction(memory,item,row,names,projection,head):
    center,scale,weights=head
    geo=torch.tensor(design(item['current'].proprio,row,names),dtype=torch.float32,device=memory.device)
    feat=torch.cat((geo,pool(memory,projection)))
    return weights[0]+((feat-center)/scale)@weights[1:]


def auxiliary(memory,item,row,names,projection,head):
    target=torch.tensor(truth(item['current'].proprio,row),dtype=torch.float32,device=memory.device)
    return F.smooth_l1_loss(prediction(memory,item,row,names,projection,head),target,beta=.02)


def calibrate(rt,labels,names,projection,head):
    ds=Windows('train');ratios=[];rt.train_mode()
    for i,row in enumerate(labels):
        item=ds.at(row['window']);fm,mem=actor(rt,item,10000+i)
        a,=torch.autograd.grad(fm,mem,retain_graph=True)
        b,=torch.autograd.grad(auxiliary(mem,item,row,names,projection,head),mem)
        assert_current(b)
        ratio=float(a.float().norm()/b.float().norm());assert np.isfinite(ratio) and ratio>0
        ratios.append(ratio)
    return .15*median(ratios),ratios


def update(rt,opt,ds,row,weight,names,projection,head,check=False):
    i=row['index'];item=ds.at(row['window']);assert item['key']==row['reference']['key'] and item['split']=='train'
    rt.train_mode(); opt.zero_grad(set_to_none=True)
    fm,_=actor(rt,item,i);fm.backward()
    video=None
    if item['future_valid'].all():
        v=rt.video_training_pass(item['current'],item['future_rgb'],110000+i);v.backward();video=float(v.detach())
    aux,evidence=None,None
    label=row['label']
    if label:
        labelled=ds.at(label['window']);assert labelled['split']=='train'
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed(label));torch.cuda.manual_seed_all(seed(label))
            with torch.set_grad_enabled(bool(weight)):
                mem=current(rt,labelled,seed(label));aux=auxiliary(mem,labelled,label,names,projection,head)
            if check and weight:
                params=[p for p in rt.e.transformer.parameters() if p.requires_grad]
                grad,*lora=torch.autograd.grad(aux,[mem,*params],retain_graph=True,allow_unused=True)
                assert_current(grad)
                magnitude=sum(float(t.float().square().sum()) for t in lora if t is not None)**.5
                assert magnitude>0
                evidence=dict(video_lora_gradient=magnitude,only_current_visible_tokens_direct=True)
            if weight:(weight*aux).backward()
    clip=torch.nn.utils.clip_grad_norm_([p for p in rt.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(clip)
    opt.step()
    return dict(step=i+1,key=item['key'],action=float(fm.detach()),video=video,
                auxiliary=float(aux.detach()) if aux is not None else None,gradient=evidence)


@torch.no_grad()
def validate(rt,p,labels,names,projection,head):
    ds=Windows('validation');rt.model.eval();rows=[];motion=[]
    for i in p['validation']:
        item=ds.get(i);a=normalized_actions(rt.predict_action(item['current'],168000+i),rt.adapter.stats)
        error=np.abs(a[:,:6]-item['actions'][:,:6]);mask=item['action_mask'][:,:6].astype(bool)
        rows.append(dict(key=item['key'],mae=float(error[mask].mean()),first_four=float(error[:4][mask[:4]].mean())))
    for row in labels:
        item=ds.at(row['window']);mem=current(rt,item,seed(row));found=prediction(mem,item,row,names,projection,head).cpu().numpy()
        expected=truth(item['current'].proprio,row)
        motion.append(dict(window=row['window'],object=row['object'],group=row['group'],moves=row['moves'],
                           error=float(np.linalg.norm(found-expected)),predicted=found.tolist()))
    return dict(action=rows,motion=motion,action_mae=mean(r['mae'] for r in rows),first_four=mean(r['first_four'] for r in rows))


def run():
    device=allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    assert_training_allowed()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(k)==v for k,v in p['sources'].items())
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',native_plan()); base,cp=pinned_model('none');opt=optimizer(rt)
    assert cp['sha256']==p['base_5k_sha256'] and load(cp['receipt'],rt,base,opt)['step']==START and rt.teacher is None
    initial=fingerprint(rt.model)
    data=read(p['motion_plan']); train=data['rows']['train'];names=sorted({r['object'] for r in train})
    labels=[r for r in data['rows']['validation'] if r['object'] in names]
    projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(16600)).cuda()/32**.5
    head=fit_head(rt,train,names,projection);assert fingerprint(rt.model)==initial and all(not v.requires_grad for v in head)
    result=validate(rt,p,labels,names,projection,head)
    reference=read(p['expected_frozen_result']);assert labels==reference['validation']
    assert np.allclose([r['predicted'] for r in result['motion']],np.asarray(reference['models']['first_reader_current'])[:,:3],atol=2e-6,rtol=0)
    selected=sorted((r for r in train if r['moves']),key=lambda r:digest(['v168_weight',r['window']]))[:8]
    scale,ratios=calibrate(rt,selected,names,projection,head)
    write(out/'initial.json',dict(validation=result,scale=scale,measured_gradient_ratios=ratios))
    results={}
    for arm in ARMS:
        load(cp['receipt'],rt,base,opt);assert fingerprint(rt.model)==initial
        seen=None;ds=Windows('train');path=out/f'{arm}.jsonl'
        with path.open('x',buffering=1) as stream:
            for i,row in enumerate(p['schedule'][:STEPS],1):
                record=update(rt,opt,ds,row,scale if arm=='object_motion' else 0.,names,projection,head,seen is None)
                seen=seen or record['gradient']
                if arm=='matched_native':assert {k:record[k] for k in ('key','action','video')}==row['reference'], record['step']
                stream.write(json.dumps(record)+'\n')
                if i%64==0:print('MOTION_ALIGNMENT_UPDATES',arm,i,flush=True)
        validation=validate(rt,p,labels,names,projection,head)
        with patch.object(recovery,'UPDATES',STEPS):
            recovered=recovery.roundtrip(rt,opt,ds,p)
        results[arm]=dict(validation=validation,gradient=seen,recovery=recovered,trace_sha256=sha(path),updates=STEPS)
        write(out/f'{arm}_completed.json',results[arm])
    assert results['matched_native']['gradient'] is None and results['object_motion']['gradient']['video_lora_gradient']>0
    write(out/'completed.json',dict(job=job,utc=now(),plan=p['identity_sha256'],node=device['NodeList'],results=results,
                                    only_original_clean=True,teacher_never_in_policy=True,new_rollouts=0,shared_writes=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
