"""Read new-motion maps from native per-location H17 features on clean data."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v100_native_relation_evaluation.inference import pinned_model
from v124_future_noise_medoid.screen import checked as base_plan, restore
from v128_clean_motion_prior.retrieval import pose

from .mine import BASE, GRID


PLAN = BASE / 'probe_plan.json'
TARGETS = BASE / 'targets.json'
REG = .12
PROJECT = 64
ARMS = ('kinematic_and_task', 'with_external_current', 'with_external_current_and_future')


def read(path):
    return json.loads(Path(path).read_text())


def external_tokens(tensor):
    exo = tensor.float().reshape(2,14,28,tensor.shape[-1])[:, :, :14]
    return exo.reshape(2,GRID,2,GRID,2,tensor.shape[-1]).mean(dim=(2,4)).flatten(1,2)


def nonvisual(proprio, task):
    xy_axis=np.linspace(-1,1,GRID)
    xy=np.stack(np.meshgrid(xy_axis,xy_axis),axis=-1).reshape(-1,2)
    design=np.c_[np.ones(len(xy)),xy,xy**2,xy[:,0]*xy[:,1]]
    state=np.r_[pose(proprio[None])[0],np.eye(10)[task]]
    return np.column_stack((design*1.,(design[:,:,None]*state).reshape(len(xy),-1)))


def average_precision(ordered):
    label = ordered.astype(bool)
    if not label.any():
        return None
    fraction = np.cumsum(label)/np.arange(1,len(label)+1)
    return float(fraction[label].mean())


def measure(truth, mask, predictions):
    global_rank = np.argsort(-predictions[mask], kind='stable')
    ordered=[]
    for y,m,p in zip(truth,mask,predictions,strict=True):
        if (y&m).any():
            stripped=p[m]
            ordered.append(y[m][np.argsort(-stripped,kind='stable')])
    assert ordered
    return dict(pooled_average_precision=average_precision(truth[mask][global_rank]),
                active_frame_average_precision=float(np.mean([average_precision(y) for y in ordered])),
                active_frame_hits_top3=sum(int(y[:3].any()) for y in ordered), active_frames=len(ordered),
                quiet_patch_positive_prevalence=float(truth[mask].mean()))


def fit_predict(x,y,mask,z):
    samples=x[mask].astype(np.float64)
    targets=y[mask].astype(np.float64)
    z=z.astype(np.float64)
    std=np.maximum(samples.std(axis=0),.001)
    samples,z=samples/std,z/std
    n,dim=samples.shape
    w=np.linalg.solve(samples.T@samples/n + np.eye(dim)*REG, samples.T@targets/n)
    return z@w


def self_test():
    f=torch.zeros(2,14,28,1)
    f[0,0:2,0:2]=3; f[1,2:4,4:6]=8; f[:,:,14:]=99
    actual=external_tokens(f.reshape(1,784,1)).squeeze(-1)
    assert actual[0,0]==3 and actual[1,9]==8 and len(torch.nonzero(actual))==2
    y=np.array([[0,1,1,0]],dtype=bool)
    assert measure(y,np.ones_like(y),np.array([[.0,.9,.8,.4]]))['pooled_average_precision']==1.
    return dict(external_grid_matched_to_native_784=True, known_motion_ranking_correct=True)


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    record=read(TARGETS)
    assert record['clean_only'] and record['source_sha256']==sha(BASE/'mine.py')
    assert record['identity_sha256']==digest({k:v for k,v in record.items() if k!='identity_sha256'})
    earliest={}
    for row in sorted(record['train'],key=lambda r: digest(['v133_phase',r['episode_index'],r['frame']])):
        earliest.setdefault(row['episode_index'],row['index'])
    _,model=pinned_model('none')
    assert len(earliest)==308 and len(record['validation'])==142
    sources=(Path(__file__),TARGETS,BASE/'mine.py',BASE/'PROBE_GPU.sbatch',ROOT/'dataset_split_v3.json')
    p=dict(utc=now(),train=sorted(earliest.values()),validation=list(range(142)),checkpoint_sha256=model['sha256'],
           sources={str(p):sha(p) for p in sources},tests=self_test(),splits_exclusive=True,
           fitted_on_clean_train_only=True, trained_policy_updates=0, Plus_or_holdout_suite_used=False)
    p['identity_sha256']=digest(p)
    write(PLAN,p)


@torch.no_grad()
def features(rt, data, rows, projection):
    output=[]
    for i,row in enumerate(rows):
        spec={key:row[key] for key in ('episode_index','frame','split','task_index')}
        sample=data.at(spec)
        current=sample['current']
        hd,mapping=rt.action_conditioning_pass(current,133000+row['index'])
        assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups']==[[0],[2,4,6,8]]
        a,b=(external_tokens(hd[17])@projection).cpu().numpy()
        output.append((nonvisual(current.proprio,row['task_index']),a,b))
        if (i+1)%50==0:
            print('NEW_VISUAL_MOTION',data.split,i+1,flush=True)
    return [np.stack(x) for x in zip(*output,strict=True)]


@torch.no_grad()
def run():
    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==value for path,value in p['sources'].items()) and p['tests']==self_test()
    base=base_plan()
    assert base['checkpoint_sha256']==p['checkpoint_sha256']
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}'
    out.mkdir()
    runtime=restore(out/'runtime',base)
    initial=fingerprint(runtime.model)
    root=read(TARGETS)
    rows={s:[root[s][i] for i in p[s]] for s in ('train','validation')}
    projection=torch.randn((2048,PROJECT),generator=torch.Generator().manual_seed(133)).cuda()/PROJECT**.5
    arrays={s:features(runtime,Windows(s),pairs,projection) for s,pairs in rows.items()}
    labels={s:np.asarray([r['future_motion'] for r in pairs],dtype=bool) for s,pairs in rows.items()}
    masks={s:np.asarray([r['past_quiet'] for r in pairs],dtype=bool) for s,pairs in rows.items()}
    result={}
    for i,arm in enumerate(ARMS):
        x,z=[np.concatenate(arrays[s][:i+1],axis=2) for s in ('train','validation')]
        values=fit_predict(x,labels['train'],masks['train'],z)
        assert np.isfinite(values).all()
        result[arm]=dict(metrics=measure(labels['validation'],masks['validation'],values),maps=values.tolist())
    assert runtime.teacher is None and fingerprint(runtime.model)==initial
    proof=dict(utc=now(),job=job,node=device['NodeList'],plan_sha256=p['identity_sha256'], status='clean_visual_motion_readouts_completed',
               heldout_rows=p['validation'], result=result, frozen_model=True, shared_assets_written=False, policy_updates=0, scored_rollouts=0)
    write(out/'completed.json',proof)
    print({k:v['metrics'] for k,v in result.items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
