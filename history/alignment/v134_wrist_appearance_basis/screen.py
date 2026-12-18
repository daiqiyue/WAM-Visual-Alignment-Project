"""Selective wrist feature stabilization fitted from naturally varying clean demonstrations."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import json
import os
from statistics import mean

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, losses, restore
from v129_motion_correspondence.mine import PLAN as PAIR_SOURCE
from v130_wrist_feature_guard.guard import wrist
from v130_wrist_feature_guard.screen import PLAN as SPLIT_SOURCE


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
RANK=8
QUANTILE=.95
BOUND=.25


def read(path):
    return json.loads(Path(path).read_text())


def vector(hidden):
    return wrist(hidden).float().mean(dim=(2,3))[0].flatten()


def identify_subspace(agree, different, rank):
    """Prefer natural paired changes when demonstrations command similar actions."""
    p,n=np.asarray(agree,dtype=np.float64),np.asarray(different,dtype=np.float64)
    _,_,rotation=np.linalg.svd(np.r_[p,n],full_matrices=False)
    compression=rotation[:min(4*rank, rotation.shape[0])].T
    p,n=p@compression,n@compression
    concern=(n.T@n)/len(n)
    support=(p.T@p)/len(p)
    regularizer=.05*np.trace(concern)/len(concern)
    assert regularizer>0
    lower=np.linalg.cholesky(concern+np.eye(len(concern))*regularizer)
    inv=np.linalg.solve(lower,np.eye(len(lower)))
    normalized=inv@support@inv.T
    eig,u=np.linalg.eigh(.5*(normalized+normalized.T))
    basis,_=np.linalg.qr(compression@inv.T@u[:,-rank:])
    assert np.allclose(basis.T@basis,np.eye(rank),atol=1e-9)
    return basis.astype(np.float32),eig[-rank:].tolist()


@dataclass
class Correction:
    basis: torch.Tensor
    centers: dict
    radius: float
    enabled: bool=False

    def shift(self, hidden, task):
        coords=(vector(hidden)-self.centers[task])@self.basis
        magnitude=float(coords.norm())
        alpha=min(BOUND,max(0.,1-self.radius/max(magnitude,1e-6)))
        return -(self.basis@coords).reshape(2,1,1,-1)*alpha,alpha,magnitude

    def memories(self, hidden, memories, task):
        shift,alpha,magnitude=self.shift(hidden,task)
        if not alpha:
            return memories,dict(alpha=0.,distance=magnitude,features_changed=False)
        output=[];changes=False
        for old in memories:
            new=old.clone()
            a=wrist(old);b=wrist(new)
            b.copy_((a.float()+shift).to(a.dtype))
            changes |= not torch.equal(a,b)
            output.append(new)
        return output,dict(alpha=alpha,distance=magnitude,features_changed=changes)


def self_test():
    rng=np.random.default_rng(134)
    p=rng.normal(size=(80,3)); n=rng.normal(size=(80,3))
    p[:,1]*=40;n[:,1]*=.1
    a,_=identify_subspace(p,n,1)
    assert abs(float(a[1,0]))>.95
    hv=torch.zeros((1,784,3));wrist(hv)[0,0,0,0,1]=196.*8
    b=torch.zeros(6,1);b[1,0]=1.
    scale=Correction(b,{'task':torch.zeros(6)},1.)
    out,log=scale.memories(hv,[hv],'task')
    assert log['features_changed'] and log['alpha']==BOUND
    assert torch.all(wrist(out[0])[0,0,:,:,1] - wrist(hv)[0,0,:,:,1]==-2.)
    assert torch.equal(out[0].reshape(2,14,28,3)[:,:,:14],hv.reshape(2,14,28,3)[:,:,:14])
    return dict(synthetic_natural_variation_direction_recovered=True, shift_uniform_and_external_unchanged=True)


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    pairing=read(PAIR_SOURCE);partition=read(SPLIT_SOURCE)
    assert pairing['clean_only'] and pairing['model_or_plus_data_read'] is False
    basis={r['episode_index'] for r in partition['moment_fit']}
    cap={r['episode_index'] for r in partition['radius_fit']}
    assert len(basis)==228 and len(cap)==80 and not basis&cap
    available=[r for r in pairing['records'] if {r[k]['episode_index'] for k in ('anchor','positive','negative')}<=basis]
    selected={}
    def proximity(row):
        q=row['positive'];return q['pose_RMS']+q['action_RMS'],row['index']
    for row in sorted(available,key=proximity):
        selected.setdefault(row['anchor']['episode_index'],row)
    assert len(selected)==228 and len({r['anchor']['task_index'] for r in selected.values()})==10
    reference=native_plan()
    paths=(Path(__file__),BASE/'SCREEN_GPU.sbatch',PAIR_SOURCE,SPLIT_SOURCE,ROOT/'dataset_split_v3.json')
    p=dict(utc=now(),basis=list(selected.values()),radius=partition['radius_fit'],validation=reference['validation_indices'],
           native=reference['checkpoint_sha256'], tests=self_test(), plan_notes='only action-agreeing shifts in clean originals inform the small subspace',
           no_Plus_fitting=True, source_sha256={str(f):sha(f) for f in paths})
    p['identity_sha256']=digest(p);write(PLAN,p)


@torch.no_grad()
def run():
    dev=allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['no_Plus_fitting'] and all(sha(f)==x for f,x in p['source_sha256'].items()) and p['tests']==self_test()
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    base=native_plan();assert p['native']==base['checkpoint_sha256']
    rt=restore(out/'runtime',base);finger=fingerprint(rt.model)
    train=Windows('train');start,agree,differ={},[],[]
    for i,row in enumerate(p['basis']):
        bundle=[]
        for role in ('anchor','positive','negative'):
            current=train.at(row[role])['current']
            f,m=rt.action_conditioning_pass(current,134000+row['index'])
            assert not m['GT_future_in_condition']
            bundle.append(vector(f[17]).cpu().numpy())
            if role=='anchor':
                start.setdefault(current.instruction,[]).append(bundle[-1])
        a,b,c=bundle;agree.append(a-b);differ.append(a-c)
        if (i+1)%50==0:print('PAIRED_CLEAN_BASIS',i+1,flush=True)
    matrix,eigen=identify_subspace(agree,differ,RANK)
    assert len(start)==10
    centers={k:torch.as_tensor(np.median(v,axis=0),device='cuda') for k,v in start.items()}
    basis=torch.as_tensor(matrix,device='cuda');magnitudes=[]
    for row in p['radius']:
        c=train.at(row)['current'];f,m=rt.action_conditioning_pass(c,600000+row['episode_index'])
        assert not m['GT_future_in_condition']
        magnitudes.append(float(((vector(f[17])-centers[c.instruction])@basis).norm()))
    assert train.coverage_report()['unique_episodes']==308
    guard=Correction(basis,centers,float(np.quantile(magnitudes,QUANTILE)))
    original=rt.memories;saved={}

    def deployed(features,current):
        memory=original(features,current)
        if not guard.enabled:return memory
        adjusted,receipt=guard.memories(features[17],memory,current.instruction)
        saved.update(receipt)
        return adjusted

    rt.memories=deployed
    valid=Windows('validation');report=[]
    for index in p['validation']:
        data=valid.get(index);c=data['current'];seed=900+index
        guard.enabled=False;bare=rt.predict_action(c,seed)
        guard.enabled=True;fixed=rt.predict_action(c,seed)
        assert rt.model.action_model.routing_trace==list(range(8))*4
        if not saved['features_changed']:assert np.array_equal(bare,fixed)
        a,b=[losses(normalized_actions(x,rt.adapter.stats),data['actions'],data['action_mask']) for x in (bare,fixed)]
        report.append(dict(index=index,episode=data['episode_index'],native_MAE=a[0],native_first4=a[1],guard_MAE=b[0],guard_first4=b[1],
                           action_changed=not np.array_equal(bare,fixed),**saved))
    assert len(report)==142 and len({r['episode'] for r in report})==71
    assert rt.teacher is None and fingerprint(rt.model)==finger
    result=dict(utc=now(),job=job,node=dev['NodeList'],status='completed_clean_wrist_subspace_screen',
                plan_sha256=p['identity_sha256'],radius=guard.radius,fit_eigenvalues=eigen,
                moments_fitted_with_all_308_clean_episodes=True,
                scores={k:mean(r[k] for r in report) for k in ('native_MAE','native_first4','guard_MAE','guard_first4')},rows=report,
                model_weight_updates=0,new_rollouts=0,shared_written=False)
    write(out/'completed.json',result);print(result['scores'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
