"""Measure the four native conditional flow steps on registered physical states."""
import csv
import json
import os
import sys
from itertools import combinations
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from research_week_20261204.joint_action_selection.background import transfer, Extractor, CurrentObservation
from research_week_20261204.joint_action_selection.extract import read, sha
from research_week_20261204.joint_action_selection.fit import save_csv
from research_week_20261204.joint_action_selection.model import distance
from v124_future_noise_medoid.consensus import normalized_actions

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'joint_action_selection/GPU_7552307'
OUT=HERE/('GPU_'+os.environ.get('SLURM_JOB_ID','unset'))

def render(suite, temp):
    OUT.mkdir(exist_ok=True)
    original=transfer.render_and_score.inputs(transfer.SNAPSHOT_JOB)
    with patch.object(transfer.render_and_score,'BASE',HERE),patch.object(transfer.render_and_score,'inputs',lambda _:original):
        transfer.render_and_score.render(transfer.SNAPSHOT_JOB,suite,temp)

def measured_obs(record,suite,temp,proto):
    case=record['case']
    stamp=read(OUT/suite/(case+'.json'))['frames']['16']
    assert stamp==read(PREVIOUS/suite/(case+'.json'))['frames']['16']
    assert stamp['archived_state_max_abs']==0 and stamp['proprio']==record['pose'] and stamp['exact_physics_hash']==record['physics']
    with np.load(temp/(case+'.npz')) as a:
        transfer.registered_score.check_arrays(a,16,stamp)
        return CurrentObservation(a['16_image'],a['16_wrist'],a['16_pose'],proto['cases'][case]['actual']['instruction'])

def routed_sample(rt,clean,background,obs,seed,mask):
    head=rt.model.action_model
    native=head.native
    assert native.num_inference_timesteps==4
    state=np.stack([np.sin(obs.proprio),np.cos(obs.proprio)],axis=-1).reshape(1,1,-1)
    schedule=[]
    def select(module,args,kwargs):
        step=len(schedule)
        t=int(kwargs['timestep'].item())
        assert step<4 and t==int((1-step/4)*native.num_timestep_buckets)
        memory=clean if mask & (1<<step) else background
        head._memories=memory
        kwargs['encoder_hidden_states']=memory[0]
        schedule.append(t)
        return args,kwargs
    hook=native.model.register_forward_pre_hook(select,with_kwargs=True)
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
            with torch.autocast('cuda',dtype=torch.bfloat16),head.routed(background):
                pred=native.predict_action(background[0],torch.from_numpy(state).cuda().to(native.dtype))
        assert len(schedule)==4 and head.routing_trace==list(range(8))*4
        return pred[0,:,:7].float().cpu().numpy()
    finally:hook.remove()

def as_commands(raw,stats):
    values=np.clip(raw,-1,1).copy()
    values[:,6]=(values[:,6]>=.5)
    lo,hi=np.array(stats['min']),np.array(stats['max'])
    physical=np.where(stats['mask'],.5*(values+1)*(hi-lo)+lo,values)
    return normalized_actions(physical,stats)

def memory(rt,obs,seed):
    features,meta=rt.action_conditioning_pass(obs,seed)
    assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
    memories=[m.to(rt.model.action_model.native.dtype) for m in rt.memories(features,obs)]
    assert len(memories)==8 and all(m.shape==(1,784,2048) for m in memories)
    return memories

@torch.no_grad()
def measure(temp):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    _,_,proto,_=transfer.render_and_score.inputs(transfer.SNAPSHOT_JOB)
    items={}; archived={}
    for suite in ('clean','plus'):
        receipt=read(PREVIOUS/(suite+'_receipt.json'))
        file=PREVIOUS/(suite+'_measurements.npz')
        assert sha(file)==receipt['sha256']
        items[suite]={r['case']:r for r in receipt['items']}
        with np.load(file) as a:
            archived.update({r['case']:draw[0] for r,draw in zip(receipt['items'],a['draws'],strict=True)})
    results=[]; commands=[]
    with TemporaryDirectory() as folder:
        e=Extractor(Path(folder)/'runtime');rt=e.rt
        for parent,c in items['clean'].items():
            co=measured_obs(c,'clean',temp,proto)
            clean=memory(rt,co,c['seed'])
            group=[(cid,r) for cid,r in items['plus'].items() if r['parent']==parent]
            assert len(group)==2
            for cid,r in group:
                assert all(c[k]==r[k] for k in ('physics','pose','seed','frame','task'))
                ob=measured_obs(r,'plus',temp,proto)
                np.testing.assert_array_equal(co.proprio,ob.proprio)
                assert co.instruction==ob.instruction
                bg=memory(rt,ob,c['seed'])
                raw=np.stack([routed_sample(rt,clean,bg,ob,c['seed'],mask) for mask in range(16)])
                assert raw.shape==(16,8,7) and np.isfinite(raw).all()
                cmds=np.stack([as_commands(v,rt.adapter.stats) for v in raw])
                for ix,ref in ((0,cid),(15,parent)):
                    np.testing.assert_array_equal(cmds[ix],archived[ref])
                for mask,(x,y) in enumerate(zip(raw,cmds)):
                    results.append(dict(case=cid,parent=parent,task=c['task'],mask=mask,
                        joint=distance(y,cmds[15]),grip_binary=np.abs(y[:,6]-cmds[15,:,6]).mean(),
                        grip_cont=np.abs(x[:,6]-raw[15,:,6]).mean(),
                        translation=np.abs(y[:,:3]-cmds[15,:,:3]).mean(),rotation=np.abs(y[:,3:6]-cmds[15,:,3:6]).mean()))
                    for step in range(8):
                        commands.append(dict(case=cid,mask=mask,step=step,grip_raw=float(x[step,6]),grip=int(y[step,6])))
            print('verified',parent,flush=True)
        e.verify()
    assert len(results)==640 and len(commands)==5120
    save_csv(OUT/'paired_scores.csv',results);save_csv(OUT/'gripper.csv',commands)
    summarize(results)

def summarize(rows):
    grouped={case:{int(r['mask']):r for r in rows if r['case']==case} for case in {r['case'] for r in rows}}
    assert len(grouped)==40 and all(len(g)==16 for g in grouped.values())
    metrics=('joint','grip_cont','grip_binary','translation','rotation');summary=[];parts=[]
    for metric in metrics:
        means=np.mean([[float(g[i][metric]) for i in range(16)] for g in grouped.values()],axis=0)
        for i,value in enumerate(means):summary.append(dict(metric=metric,mask=i,error=value))
        allparts=[]
        for k in range(4):
            v=sum(factorial(i.bit_count())*factorial(3-i.bit_count())/24*(means[i]-means[i|1<<k]) for i in range(16) if not i & (1<<k))
            parts.append(dict(metric=metric,step=k+1,contribution=v,fraction=v/means[0],single_error=means[1<<k],omit_error=means[15^(1<<k)]))
            allparts.append(v)
        np.testing.assert_allclose(sum(allparts),means[0]-means[15],atol=1e-8)
    save_csv(OUT/'subset_summary.csv',summary);save_csv(OUT/'step_contributions.csv',parts)
    (OUT/'completed.json').write_text(json.dumps(dict(pairs=40,physical_starts=20,conditions=16,endpoint_identity_checks=80,
            protocol=sha(HERE/'protocol.md'),scores=sha(OUT/'paired_scores.csv'),grips=sha(OUT/'gripper.csv'),
            training_updates=0,new_rollouts=0),indent=2))
if __name__=='__main__':
    suite=sys.argv[1];temp=Path(sys.argv[2])
    if suite=='measure':measure(temp)
    else:render(suite,temp)
