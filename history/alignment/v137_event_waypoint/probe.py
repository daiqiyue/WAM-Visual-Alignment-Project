"""Test whether native action-facing vision predicts clean event waypoints."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v110_key_selected_evaluation.dispatch_ood import observe
from v124_future_noise_medoid.screen import checked as base_plan, restore
from v136_wrist_local_tracking.probe import fingerprint

from .mine import BASE, OUT, fit, measure


PLAN=BASE/'probe_plan.json'
ARMS={
    'pose_task_history': (),
    'pose_plus_external_current': ((0,0),),
    'pose_plus_wrist_current': ((0,1),),
    'pose_plus_dual_current': ((0,0),(0,1)),
    'pose_plus_dual_current_and_future': ((0,0),(0,1),(1,0),(1,1)),
}


def pool(h):
    assert h.ndim==3 and h.shape[:2]==(1,784)
    width=h.shape[-1]
    # Native order is latent time, vertical pixel, camera, horizontal pixel.
    grouped=h.float().reshape(2,2,7,2,2,7,width)
    return grouped.mean(dim=(2,5)).permute(0,2,1,3,4).reshape(2,2,4,width)


def tests():
    values=torch.zeros(2,14,28,1)
    values[0,7:14,0:7]=2.
    values[1,0:7,21:28]=5.
    pooled=pool(values.reshape(1,784,1)).squeeze(-1)
    assert pooled[0,0,2]==2. and pooled[1,1,1]==5. and torch.count_nonzero(pooled)==2
    return dict(read_actual_camera_and_time_order=True,  spatial_four_quadrants=True)


def freeze():
    assert not PLAN.exists()
    source=read(OUT)
    assert source['identity_sha256']==digest({k:v for k,v in source.items() if k!='identity_sha256'})
    assert source['status']=='clean_waypoint_targets_and_pose_baseline' and not source['Plus_access']
    assert observe(source['job'])==('COMPLETED','0:0') and all(sha(k)==v for k,v in source['source_hashes'].items())
    val=source['probe_validation']
    assert len({i['task_index'] for i in val})==10 and len({i['episode_index'] for i in val})>=35
    native=base_plan()
    paths=(Path(__file__),BASE/'PROBE_GPU.sbatch',BASE/'mine.py',OUT,
           ROOT/'alignment/v136_wrist_local_tracking/probe.py',ROOT/'dataset_split_v3.json')
    p=dict(utc=now(),native=native['checkpoint_sha256'],readout_arms={a:[list(k) for k in v] for a,v in ARMS.items()},
           training_indices=[r['index'] for r in source['probe_train']],validation_indices=[r['index'] for r in val],
           training_video='current unmodified clean frames only; native independent future noise',
           task='3D waypoint regression with the same pose/task/history baseline in all arms',
           no_future_inputs=True, no_policy_updates=True, sources={str(p):sha(p) for p in paths}, tests=tests())
    p['identity_sha256']=digest(p)
    write(PLAN,p)


@torch.no_grad()
def obtain(rt, rows, split, projection):
    data=Windows(split); result=[]
    for j,row in enumerate(rows,1):
        spec={k:row[k] for k in ('episode_index','frame','split','task_index')}
        assert spec['split']==split
        item=data.at(spec)
        current=item['current']
        h,meta=rt.action_conditioning_pass(current,137000+row['index'])
        assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
        assert meta['latent_rgb_groups']==[[0],[2,4,6,8]]
        tokens=h[17].float()
        visual=(pool(F.layer_norm(tokens,(tokens.shape[-1],)))@projection).flatten(2).cpu().numpy()
        result.append(visual)
        if j%50==0:
            print('WAYPOINT_FEATURES',split,j,flush=True)
    assert data.coverage_report()['unique_episodes']==len({row['episode_index'] for row in rows})
    return np.stack(result)


def input_vector(rows, extra, visible):
    baseline=np.asarray([r['observed'] for r in rows])
    return np.column_stack((baseline, *[extra[:,t,c] for t,c in visible]))


def evaluate_numpy(proof, x, z):
    train, val=(proof[f'probe_{label}'] for label in ('train','validation'))
    y,v=(np.asarray([row['waypoint'] for row in rows]) for rows in (train,val))
    outcomes={}
    for arm, features in ARMS.items():
        estimates=fit(input_vector(train,x,features),y,input_vector(val,z,features))
        assert np.isfinite(estimates).all()
        outcomes[arm]=dict(metrics=measure(estimates,v,val),prediction=estimates.tolist())
    before=np.array(proof['cpu_baseline']['pose_task_history']['errors'])
    assert np.allclose(before,outcomes['pose_task_history']['metrics']['errors'],atol=1e-11,rtol=1e-9)
    rng=np.random.default_rng(137)
    by_episode=np.asarray([row['episode_index'] for row in val]); episodes=np.unique(by_episode)
    indices=rng.integers(len(episodes),size=(10000,len(episodes)))
    for arm in ARMS:
        after=np.array(outcomes[arm]['metrics']['errors'])
        delta=np.asarray([(after[by_episode==ep]-before[by_episode==ep]).mean() for ep in episodes])
        outcomes[arm]['episode_paired']=dict(delta=float(delta.mean()),improved=int((delta<0).sum()),n=len(delta),
            bootstrap_95=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist())
    return outcomes


def run():
    info=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['tests']==tests() and all(sha(k)==v for k,v in p['sources'].items())
    prior=base_plan(); assert prior['checkpoint_sha256']==p['native']
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'GPU_{job}';out.mkdir()
    rt=restore(out/'runtime',prior)
    names=tuple(k for k,v in rt.model.named_parameters() if v.requires_grad)
    assert len(names)==336
    before=fingerprint(rt.model,names)
    rt.model.eval().requires_grad_(False)
    source=read(OUT)
    train,val=(source[f'probe_{label}'] for label in ('train','validation'))
    assert [r['index'] for r in train]==p['training_indices'] and [r['index'] for r in val]==p['validation_indices']
    assert not {r['episode_index'] for r in train}&{r['episode_index'] for r in val}
    projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(137)).cuda()/32**.5
    x,z=(obtain(rt,rows,split,projection) for split,rows in (('train',train),('validation',val)))
    result=evaluate_numpy(source,x,z)
    assert before==fingerprint(rt.model,names) and rt.teacher is None
    write(out/'completed.json',dict(utc=now(),status='verified_clean_event_waypoint_readouts',job=job,node=info['NodeList'],
          plan_sha256=p['identity_sha256'], weights_unchanged=True,policy_updates=0,rollouts=0,Plus_frames=0,
          validation_indices=p['validation_indices'],results=result))
    print({name:rows['metrics']['mean_endpoint_error'] for name,rows in result.items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
