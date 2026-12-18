"""Compare current camera features on disjoint clean pre-grasp observations."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v124_future_noise_medoid.screen import PLAN as NATIVE_PLAN, checked as native_plan, restore
from v136_wrist_local_tracking.probe import fingerprint
from v137_event_waypoint.mine import fit
from v137_event_waypoint.probe import pool, tests
from v141_clean_carry_targets.pose_probe import BASE, LABEL, PROOF, contrast, input_vector


PLAN = BASE/'vision_plan.json'
ARMS = {'pose':(), 'pose_wrist':(1,), 'pose_external':(0,), 'pose_dual':(0,1)}


def ids(rows):
    return [[r['episode'],r['anchor']] for r in rows]


def freeze():
    assert not PLAN.exists()
    lab, base = read(LABEL),read(PROOF)
    assert base['source_sha256']==sha(LABEL) and not lab['Plus_data_read'] and lab['clean_only'] and base['observed_elapsed_without_future_length']
    assert all(sha(path)==h for path,h in lab['sources_sha256'].items())
    train, val = (lab['per_event'][name] for name in ('train','validation'))
    assert len(train)==542 and len(val)==124 and len({r['episode'] for r in train})==308 and len({r['episode'] for r in val})==71
    assert not {r['episode'] for r in train}&{r['episode'] for r in val}
    paths=(Path(__file__),BASE/'VISION_GPU.sbatch', BASE/'pose_probe.py',LABEL,PROOF,NATIVE_PLAN,
           ROOT/'alignment/v137_event_waypoint/probe.py')
    source=native_plan()
    p = dict(utc=now(), checkpoint_sha256=source['checkpoint_sha256'], train=ids(train), validation=ids(val),
             arms={k:list(v) for k,v in ARMS.items()},clean_only=True, no_true_future_model_input=True,
             model_updates=0, inputs='Native current H17 slots by camera and quadrant, pre-anchor robot state and recent change, task, elapsed time',
             comparisons='Compare all arms. Main visual candidate is dual camera. Judge held-out balanced accuracy and sign within 34 same-task pose-matched pairs.',
             source={str(r):sha(r) for r in paths},tests=tests())
    p['identity_sha256']=digest(p);write(PLAN,p)


@torch.no_grad()
def extract(rt, records, split, projection):
    windows=Windows(split); result=[]
    for j,r in enumerate(records,1):
        assert r['split']==split
        row=dict(episode_index=r['episode'], frame=r['anchor'], task_index=r['task'], split=split)
        item=windows.at(row)
        assert item['episode_index']==r['episode'] and item['split']==split
        current=item['current']
        seed=141000 + 10000*r['episode'] + r['anchor']
        tensors,meta=rt.action_conditioning_pass(current,seed)
        assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
        assert meta['latent_rgb_groups']==[[0],[2,4,6,8]]
        h=tensors[17].float(); current_slot=pool(F.layer_norm(h,(h.shape[-1],)))[0]
        result.append((current_slot@projection).flatten(1).cpu().numpy())
        if j%100==0:print('CARRY_FEATURES',split,j,flush=True)
    assert windows.coverage_report()['unique_episodes']==len({r['episode'] for r in records})
    return np.stack(result)


def run():
    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==value for path,value in p['source'].items()) and p['tests']==tests()
    prior=native_plan();assert p['checkpoint_sha256']==prior['checkpoint_sha256']
    lab,base=read(LABEL),read(PROOF)
    train,val=(lab['per_event'][label] for label in ('train','validation'))
    assert ids(train)==p['train'] and ids(val)==p['validation']
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',prior)
    names=tuple(name for name,v in rt.model.named_parameters() if v.requires_grad)
    assert len(names)==336
    before=fingerprint(rt.model,names)
    rt.model.eval().requires_grad_(False)
    projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(141)).cuda()/32**.5
    x,z=(extract(rt,rows,split,projection) for split,rows in (('train',train),('validation',val)))
    labels=np.asarray([r['large_lift_and_retained_aperture'] for r in train],dtype=float)
    matching=lab['metrics']['validation']['nearest_opposite_pairs']
    x_pose,z_pose=(input_vector(rows,'task_elapsed_pose') for rows in (train,val))
    results={}
    for name,cameras in ARMS.items():
        a=np.column_stack((x_pose,*[x[:,i] for i in cameras]));b=np.column_stack((z_pose,*[z[:,i] for i in cameras]))
        results[name]=contrast(val,fit(a,labels,b),matching)
    assert np.allclose(results['pose']['heldout_pose_scores'],base['metrics']['task_elapsed_pose']['heldout_pose_scores'],atol=1e-12,rtol=1e-10)
    assert before==fingerprint(rt.model,names) and rt.teacher is None
    write(out/'completed.json',dict(utc=now(), job=job, node=device['NodeList'],plan_sha256=p['identity_sha256'],
          status='frozen_clean_carry_visibility_complete',weights_identical=True,policy_updates=0,rollouts=0,
          Plus_frames=0,train_events=len(train),validation_events=len(val),matched_pairs=len(matching),results=results))
    print({a:{k:v for k,v in score.items() if k!='heldout_pose_scores'} for a,score in results.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');args=parser.parse_args()
    freeze() if args.freeze else run()
