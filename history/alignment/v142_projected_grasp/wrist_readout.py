"""Check whether local wrist tokens predict a clean expert's grip location."""

import argparse
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v124_future_noise_medoid.screen import PLAN as BASELINE_PLAN, checked as native_plan, restore
from v136_wrist_local_tracking.probe import fingerprint
from v137_event_waypoint.mine import fit
from v141_clean_carry_targets.pose_probe import input_vector, LABEL
from v142_projected_grasp.pose_action_control import BASE, GEOM, joined, summarize_location


PLAN=BASE/'wrist_readout_plan.json'
GRID=14
ARMS=('pose','wide_wrist','local_wrist')


def keys(rows):
    return [[r['episode'],r['anchor']] for r in rows]


def coordinates(device='cpu'):
    line=(torch.arange(GRID,device=device)+.5)*2/GRID-1
    yy,xx=torch.meshgrid(line,line,indexing='ij')
    return torch.stack((xx,yy),dim=-1)


def wrist_context(tokens):
    # The action expert uses time, vertical, camera, horizontal as its flat order.
    return tokens.reshape(2,GRID,2,GRID,tokens.shape[-1])[0,:,1]


def visual_summary(patches,center,sigma,grid):
    offset=(grid-center)*GRID/2
    weight=torch.exp(-offset.square().sum(-1)/(2*sigma**2))
    weight=weight/weight.sum()
    eyes=torch.stack((torch.ones_like(weight),offset[...,0]/sigma,offset[...,1]/sigma),dim=-1)
    return torch.einsum('hw,hwk,hwd->kd',weight,eyes,patches).flatten()


def tests():
    marker=torch.zeros(2,GRID,2,GRID,1);marker[0,3,1,9]=2.; marker[1,3,1,9]=5.; marker[0,3,0,9]=7.
    wrist=wrist_context(marker.reshape(1,-1,1)); assert wrist[3,9,0]==2. and wrist.sum()==2.
    grid=coordinates();near=visual_summary(wrist,grid[3,9],1.5,grid);far=visual_summary(wrist,grid[10,2],1.5,grid)
    assert near[0]>far[0] and near.shape==(3,)
    return dict(current_wrist_token_order_exact=True,local_context_lowers_far_contribution=True)


def freeze():
    report=read(BASE/'rgb_geometry_serialization_retry.json');job=report['job']
    code=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','State,ExitCode'],text=True).strip()
    assert code=='COMPLETED|0:0'
    completed=BASE/f'RGB_{job}/completed.json'; image=read(completed)
    assert image['status']=='complete_clean_rgb_pixel_and_gripper_only_visibility' and not image['used_Plus']
    assert image['training_frames_generated']==image['model_updates']==0
    assert all(sha(path)==value for path,value in image['sources'].items())
    marker=completed.with_name('marker_axes.json'); assert sha(marker)==image['marker_axes_sha256']
    sign=image['raw_and_policy_axis_signs']['policy']; label=','.join(str(i) for i in sign)
    direction=BASE/'dataset_pixel_axes.json'; observed=read(direction)
    assert observed['only_original_clean_images'] and observed['signs']==sign
    assert all(sha(path)==value for path,value in observed['source_sha256'].items())
    assert observed['wins'][label]>=.8*observed['measured']
    source=read(GEOM); labels=read(LABEL)
    x,z=(joined(labels,source,s)[0] for s in ('train','validation'))
    files=(Path(__file__),BASE/'WRIST_READOUT_GPU.sbatch',GEOM,LABEL,completed,marker,BASELINE_PLAN,BASE/'pose_action_control.py',direction)
    native=native_plan()
    p=dict(utc=now(),checkpoint=native['checkpoint_sha256'],label_axes=sign,train=keys(x),val=keys(z),arms=list(ARMS),
           strict_current_observations=True,only_clean=True,sources={str(s):sha(s) for s in files},tests=tests(),
           clearance=str(completed),comparison='Local and wide wrist summaries both use 96 features. Local must lower mean and median error against pose and wide to qualify for any later policy step.')
    p['identity_sha256']=digest(p);assert not PLAN.exists();write(PLAN,p)


def controls(train,val,y):
    x,z=(input_vector(r,'task_elapsed_pose') for r in (train,val))
    y0=fit(x,y,z).clip(-1,1)
    groups=np.asarray([int(digest(['v142_grip_pose_fold',r['episode']])[:10],16)%5 for r in train]); cross=np.empty_like(y)
    for block in range(5):
        held=groups==block
        assert held.any() and (~held).any()
        assert not {r['episode'] for r,g in zip(train,held) if g}&{r['episode'] for r,g in zip(train,held) if not g}
        cross[held]=fit(x[~held],y[~held],x[held]).clip(-1,1)
    return cross,y0


@torch.no_grad()
def extract(runtime,rows,split,pose_projection,axis,projector):
    ds=Windows(split); grid=coordinates('cuda'); output={'wide_wrist':[],'local_wrist':[]}
    for j,(r,pixel_prior) in enumerate(zip(rows,pose_projection,strict=True),1):
        item=ds.at(dict(episode_index=r['episode'],task_index=r['task'],frame=r['anchor'],split=split))
        assert item['split']==split and item['episode_index']==r['episode']
        hid,meta=runtime.action_conditioning_pass(item['current'],142000+r['episode']*10000+r['anchor'])
        assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
        raw=wrist_context(hid[17].float()); wrist=F.layer_norm(raw,(raw.shape[-1],))@projector
        prior=torch.as_tensor(pixel_prior*axis,device='cuda',dtype=torch.float32)
        for name,center,scale in (('wide_wrist',torch.zeros_like(prior),6.),('local_wrist',prior,1.5)):
            output[name].append(visual_summary(wrist,center,scale,grid).cpu().numpy())
        if j%100==0:print('WRIST_GRIP_FEATURES',split,j,flush=True)
    assert len({r['episode'] for r in rows})==ds.coverage_report()['unique_episodes']
    return {k:np.stack(v) for k,v in output.items()}


def run():
    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(s)==h for s,h in p['sources'].items()) and p['tests']==tests()
    schema=native_plan();assert schema['checkpoint_sha256']==p['checkpoint']
    geometry,labels=(read(x) for x in (GEOM,LABEL));(train,y,_),(val,target,_)=map(lambda split:joined(labels,geometry,split),('train','validation'))
    assert keys(train)==p['train'] and keys(val)==p['val']
    prior,valid_pose=controls(train,val,y)
    out=BASE/f"WRIST_{os.environ['SLURM_JOB_ID']}";out.mkdir();rt=restore(out/'runtime',schema)
    trainable=tuple(name for name,v in rt.model.named_parameters() if v.requires_grad)
    assert len(trainable)==336
    frozen=fingerprint(rt.model,trainable);rt.model.eval().requires_grad_(False)
    projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(142)).cuda()/32**.5
    axis=np.asarray(p['label_axes'])
    x,z=(extract(rt,data,split,center,axis,projection) for data,split,center in ((train,'train',prior),(val,'validation',valid_pose)))
    assert frozen==fingerprint(rt.model,trainable) and rt.teacher is None
    y_hat={'pose':valid_pose}
    for method in ('wide_wrist','local_wrist'):
        y_hat[method]=np.clip(valid_pose+fit(x[method],y-prior,z[method]),-1,1)
    scores={k:summarize_location(v,target) for k,v in y_hat.items()}
    obstruction_rows=read(p['clearance'])['rows']
    blocked={(r['episode'],r['anchor']):r['scores']['close_grip']['blocked_by_gripper']
             for r in obstruction_rows if r['split']=='validation'}
    groups=np.asarray([blocked[r['episode'],r['anchor']] for r in val],dtype=bool)
    stratified={name:{method: summarize_location(estimate[scope],target[scope])
                     for method,estimate in y_hat.items()}
                for name,scope in (('gripper_blocked',groups),('clear_of_gripper',~groups))}
    passed=all(scores['local_wrist'][k]<scores[ref][k] for k in ('mean_error_tokens','median_error_tokens') for ref in ('pose','wide_wrist'))
    write(out/'completed.json',dict(utc=now(),job=os.environ['SLURM_JOB_ID'],node=device['NodeList'],plan_sha256=p['identity_sha256'],
        weights_unchanged=True,training_events=len(train),heldout_events=len(val),only_clean=True,policy_updates=0,rollouts=0,
        main_comparison_passed=passed,scope='The pose prior centers pooling, never ground-truth location.',scores=scores,
        predicted_xy={k:v.tolist() for k,v in y_hat.items()},validation=p['val'],descriptive_by_self_occlusion=stratified))
    print({a:{k:v for k,v in m.items() if k!='rows'} for a,m in scores.items()},passed,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--freeze',action='store_true');args=cli.parse_args();freeze() if args.freeze else run()
