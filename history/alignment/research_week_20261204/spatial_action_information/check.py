"""Probe frozen, matched coarse visual features on clean expert actions."""
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.linalg import solve

from absolute_kv_teacher_feasibility.probe import checked as feature_plan
from native_kv_weight_followup.segments import checked as initialization_plan
from native_kv_weight_followup.training import restore
from native_kv_weight_followup.update import CurrentTeacher, action_seed
from v67_arps.utils import fingerprint
from v6.data import Windows
from v97_temporal_correspondence.objective import native_fields
from v499_authorized_ice_evaluation.dispatch import live_allocation
from v508_paired_visual_training_path.losses import capture
from research_week_20261204.clean_action_information.probe import normalized_gram,save_csv


HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'clean_action_information'
N=924

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def quadrants(field):
    """Return horizontal, vertical, diagonal contrasts; a constant field maps to zero."""
    assert field.shape[:2]==(2,64)
    q=field.reshape(2,2,4,2,4,-1).mean(dim=(2,4))
    tl,tr,bl,br=q[:,0,0],q[:,0,1],q[:,1,0],q[:,1,1]
    return torch.stack(((tl+bl-tr-br)/4,(tl+tr-bl-br)/4,(tl+br-tr-bl)/4),dim=1)

def task_centered(a,task):
    out=a.astype(np.float64)
    for t in range(10):
        out[task==t]-=out[:N][task[:N]==t].mean(axis=0)
    return out

@torch.no_grad()
def extract(config,out,temp):
    plan=feature_plan(); records=read(config['extraction_record'])['windows']
    prior=read(PRIOR/'plan.json'); samples=plan['samples']
    rt,opt=restore(temp/'runtime',initialization_plan());rt.model.eval()
    assert fingerprint(rt.model)==plan['checkpoint']['fingerprint'] and rt.teacher is None and rt.video_offset==0
    encoder=CurrentTeacher();datasets={sp:Windows(sp) for sp in ('train','validation')}
    with np.load(prior['features']) as archive:
        tmean=archive['teacher_mean'];nmean=archive['native_mean']
    assert tmean.shape==(1066,2,1024) and nmean.shape==(1066,4,2,2,768)
    t_sp=[];n_sp=[];poses=[];commands=[];ep=[];task=[];phase=[]
    for i,(row,old) in enumerate(zip(samples,records,strict=True)):
        spec=row['spec'];sp='train' if i<N else 'validation'
        assert spec==old['spec'] and spec['split']==sp and old['ordinal']==i
        ds=datasets[sp];item=ds.at(spec);assert item['key']==old['key']
        coords=encoder.current(item,ds)[0]
        np.testing.assert_array_equal(coords.mean(-2).float().cpu().numpy(),tmean[i])
        t_sp.append(quadrants(coords).float().cpu().numpy())
        ft,mapping=rt.action_conditioning_pass(item['current'],100000+row['index'])
        assert not mapping['GT_future_in_condition'] and mapping['camera_order']==['external','wrist']
        mem=rt.memories(ft,item['current'])
        # The action target is removed from the action pass used for feature collection.
        dummy=dict(item,actions=np.zeros_like(item['actions']))
        with action_seed(row['index']),capture(rt.model.action_model) as kv:rt.action_loss(mem,dummy)
        parts=[]
        for layer in range(4,8):
            for k,kind in enumerate(('k','v')):
                src=kv[layer,kind]
                assert all(torch.equal(src[0],v) for v in src[1:])
                field=native_fields(src[:1])[0,0]
                np.testing.assert_array_equal(field.mean(-2).cpu().numpy(),nmean[i,layer-4,:,k])
                parts.append(quadrants(field).cpu().numpy())
        n_sp.append(np.concatenate(parts,axis=-1))
        poses.append(item['current'].proprio.copy());assert item['action_mask'][:,:6].all()
        commands.append(item['actions'][:,:6].copy())
        ep.append(spec['episode_index']);task.append(spec['task_index']);phase.append(row['phase']*(1 if i<N else 2))
        if (i+1)%100==0:print('clean windows matched',i+1,flush=True)
    assert fingerprint(rt.model)==plan['checkpoint']['fingerprint'] and rt.teacher is None
    with np.load(prior['readout']) as fit:
        nmean=nmean.transpose(0,2,1,3,4).reshape(1066,2,-1)
        ng=[];tg=[];ns=[];ts=[]
        task=np.asarray(task)
        for v in (0,1):
            yscale=fit[f'view{v}_y_scale'];xscale=fit[f'view{v}_x_scale']
            ng.append((nmean[:,v]-fit[f'view{v}_task_y'][task])/yscale)
            tg.append((tmean[:,v]-fit[f'view{v}_task_x'][task])/xscale)
            ns.append(task_centered(np.asarray(n_sp)[:,v],task)/yscale)
            ts.append(task_centered(np.asarray(t_sp)[:,v],task)/xscale)
    grams={k:normalized_gram(np.concatenate(x,axis=-1),N) for k,x in [('native_mean',ng),('teacher_mean',tg),('native_space',ns),('teacher_space',ts)]}
    # Match the previous probe's float64 state preprocessing from parquet.
    pose=np.array(poses,dtype=np.float64)
    state=np.stack((np.sin(pose),np.cos(pose)),axis=-1).reshape(len(pose),-1)
    sd=state[:N].std(0);state=(state-state[:N].mean(0))/np.where(sd>1e-6,sd,1)
    phase=np.array(phase)
    grams['context']=(normalized_gram(np.eye(30)[3*task+phase],N)+normalized_gram(np.eye(10)[task,:,None]*state[:,None,:],N))/2
    perm=np.arange(len(task))
    for t in range(10):
        for ph in range(3):
            group=np.flatnonzero((task[:N]==t)&(phase[:N]==ph))
            order=np.random.default_rng(config['shuffle_seed']+3*t+ph).permutation(group)
            perm[order]=np.roll(order,1)
    assert np.all(perm[:N]!=np.arange(N)) and np.array_equal(perm[N:],np.arange(N,len(task)))
    grams['teacher_space_shuffled']=grams['teacher_space'][np.ix_(perm,perm)]
    return grams,np.asarray(commands),np.asarray(ep),task

def main():
    live_allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    cfg=read(HERE/'plan.json');assert all(sha(p)==v for p,v in cfg['sources'].items())
    out=HERE/('GPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    with TemporaryDirectory() as temp:k,y,ep,task=extract(cfg,out,Path(temp))
    assert len(set(ep[:N]))==308 and len(set(ep[N:]))==71 and not set(ep[:N])&set(ep[N:])
    center=y[:N].mean(axis=0,dtype=np.float64);rows=[];detail=[];errors={}
    for name,terms in cfg['probes'].items():
        kernel=sum(k[t] for t in terms)
        coef=solve(kernel[:N,:N]+cfg['ridge']*np.eye(N),(y[:N]-center).reshape(N,-1),assume_a='pos')
        pred=(kernel[N:,:N]@coef).reshape(-1,8,6)+center
        err=np.abs(pred-y[N:]);errors[name]=err.mean(axis=(1,2))
        rows.append(dict(probe=name,MAE=err.mean(),translation_MAE=err[:,:,:3].mean(),rotation_MAE=err[:,:,3:].mean()))
    historical=read(PRIOR/'CPU_7541608/receipt.json')['metrics']
    for p in ['context','context_native','context_raw_teacher']:
        a=next(r['MAE'] for r in rows if r['probe']==p)
        b=next(r['MAE'] for r in historical if r['probe']==p)
        assert abs(a-b)<1e-8,(p,a,b)
    comparison=[]
    for a,b in cfg['contrasts']:
        diffs=[]
        for e in sorted(set(ep[N:])):
            ix=np.flatnonzero(ep[N:]==e);assert len(ix)==2
            d=float((errors[a][ix]-errors[b][ix]).mean());diffs.append(d)
            detail.append(dict(probe=a,comparison=b,episode=int(e),task=int(task[N+ix[0]]),MAE_change=d))
        comparison.append(dict(probe=a,comparison=b,MAE_change=np.mean(diffs),episodes_improved=int((np.asarray(diffs)<0).sum()),episodes=len(diffs)))
    save_csv(out/'metrics.csv',rows);save_csv(out/'paired.csv',comparison);save_csv(out/'episodes.csv',detail)
    (out/'receipt.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'plan.json'),GPU_job=os.environ['SLURM_JOB_ID'],
        checkpoint_unchanged=True,matched_teacher_and_native_means=1066,crosschecked_historical_probes=3,
        train_episodes=308,validation_episodes=71,policy_updates=0,new_rollouts=0,shared_asset_writes=0,
        MAE=rows,contrasts=comparison),indent=2)+'\n')
    print('spatial probe complete',comparison,flush=True)
if __name__=='__main__':main()
