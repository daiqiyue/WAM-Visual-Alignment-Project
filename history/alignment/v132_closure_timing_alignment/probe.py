"""Does native visual memory predict demonstrated closing timing beyond proprioception?"""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v100_native_relation_evaluation.inference import pinned_model
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v128_clean_motion_prior.retrieval import pose

from .mine import BASE


PLAN = BASE/'probe_plan.json'
TARGETS = BASE/'targets.json'
DIM = 128
REGULARIZER = .2
FEATURES = {'proprio': ('pose',), 'external_current_future': ('pose', 'external0', 'external1'),
            'wrist_current': ('pose', 'wrist0'), 'wrist_current_future': ('pose','wrist0','wrist1')}


def read(path):
    import json

    return json.loads(Path(path).read_text())


def contrast_models(train, val, permutation):
    rows = {}
    for name, keys in FEATURES.items():
        x = np.column_stack([train[k] for k in keys]).astype(np.float64)
        y = np.column_stack([val[k] for k in keys]).astype(np.float64)
        scale = x.std(axis=0).clip(.0001)
        x, y = x/scale, y/scale
        n, p = x.shape
        # Regression on positive-minus-negative scores; prior transfers across demonstrations only.
        beta = np.linalg.solve(x.T@x/n + np.eye(p)*REGULARIZER, x.mean(axis=0))
        shuffled = np.linalg.solve(x.T@x/n + np.eye(p)*REGULARIZER, (x*permutation[:, None]).mean(axis=0))
        score = y@beta
        assert np.isfinite(score).all()
        rows[name] = dict(margins=score.tolist(), correct=int((score>0).sum()), n=len(y),
                          accuracy=float((score>0).mean()), shuffled_labels_correct=int((y@shuffled>0).sum()))
    return rows


def pooled(h):
    # Camera, temporal slot, 2×2 spatial cells, native H17 channels.
    mem = h.float().reshape(2,14,2,14,h.shape[-1]).permute(2,0,1,3,4)
    return mem.reshape(2,2,2,7,2,7,h.shape[-1]).mean(dim=(3,5)).flatten(2)


def self_test():
    h=torch.zeros(1,784,1).reshape(2,14,2,14,1)
    h[0,:7,1,7:]=2
    h[1,7:,0,:7]=3
    actual=pooled(h.reshape(1,784,1))
    assert actual[1,0,1]==2 and actual[0,1,2]==3 and torch.count_nonzero(actual)==2
    names=('pose','external0','external1','wrist0','wrist1')
    mock={k:np.zeros((8,1)) for k in names}
    mock['wrist0'][:]=1.
    result=contrast_models(mock,mock,np.asarray([1.,-1.]*4))
    assert result['proprio']['correct']==result['wrist_current']['shuffled_labels_correct']==0
    assert result['wrist_current']['correct']==8
    return {'checked_camera_temporal_quadrant_locations':True,'known_wrist_signal_recovered':True}


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    events = read(TARGETS)
    assert events['identity_sha256']==digest({k:v for k,v in events.items() if k!='identity_sha256'})
    assert not events['read_Plus_data'] and events['source_sha256']==sha(BASE/'mine.py')
    selected = {}
    for idx, row in sorted(enumerate(events['train']), key=lambda p: digest(['native-closure-fit',p[1]['positive']])):
        selected.setdefault(row['positive']['episode_index'], idx)
    assert len(selected)==308 and len({r['positive']['episode_index'] for r in events['validation']})==71
    _, model = pinned_model('none')
    files = (Path(__file__), TARGETS, BASE/'mine.py', BASE/'PROBE_GPU.sbatch', ROOT/'dataset_split_v3.json',
             ROOT/'alignment/v124_future_noise_medoid/plan.json')
    p = dict(utc=now(), model_sha256=model['sha256'], train=sorted(selected.values()),
             validation=list(range(len(events['validation']))), source={str(x):sha(x) for x in files},
             clean_train_only=True, Plus_selection=False, tests=self_test(), feature_names=FEATURES, seeded_projection_dim=DIM,
             response='pairwise near-versus-far closure ordinal prediction; no inferred physical contact')
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print(f"Fixed {len(p['train'])} fit pairs and {len(p['validation'])} clean holdout pairs",flush=True)


@torch.no_grad()
def differences(rt, data, pairs, matrix):
    cache = {}
    result = {k:[] for k in ('pose','external0','external1','wrist0','wrist1')}
    for i, pair in enumerate(pairs):
        rows = []
        for role in ('positive','negative'):
            spec=pair[role]
            assert spec['split']==data.split
            key=spec['episode_index'],spec['frame']
            if key not in cache:
                current=data.at(spec)['current']
                seed = 132000+spec['episode_index']*1000+spec['frame']
                h, inherited=rt.action_conditioning_pass(current,seed)
                assert not inherited['GT_future_in_condition'] and inherited['latent_rgb_groups']==[[0],[2,4,6,8]]
                projected=(pooled(h[17]) @ matrix).cpu().numpy()
                cache[key]=dict(pose=pose(current.proprio[None,:])[0], external0=projected[0,0], external1=projected[0,1],
                                wrist0=projected[1,0], wrist1=projected[1,1])
            rows.append(cache[key])
        for name in result:
            result[name].append(rows[0][name]-rows[1][name])
        if (i+1)%50==0:
            print('CLOSURE_PROBE',data.split,i+1,len(cache),flush=True)
    return {k:np.stack(v) for k,v in result.items()}, len(cache)


@torch.no_grad()
def run():
    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==value for path,value in p['source'].items()) and p['clean_train_only']
    assert p['tests']==self_test()
    base=native_plan()
    assert base['checkpoint_sha256']==p['model_sha256']
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}'
    out.mkdir()
    rt=restore(out/'runtime',base)
    before=fingerprint(rt.model)
    projection=torch.randn((4*2048,DIM),generator=torch.Generator().manual_seed(132)).cuda()/DIM**.5
    targets=read(TARGETS)
    rows={split:[targets[split][idx] for idx in p[split]] for split in ('train','validation')}
    fit_data, fit_windows=differences(rt,Windows('train'),rows['train'],projection)
    val_data, val_windows=differences(rt,Windows('validation'),rows['validation'],projection)
    perm = np.random.default_rng(132).permutation(np.r_[np.ones(154),-np.ones(154)])
    result=contrast_models(fit_data,val_data,perm)
    assert fingerprint(rt.model)==before and rt.teacher is None
    review=dict(utc=now(),status='completed_native_closure_readout_probe',job=job,node=device['NodeList'],
                plan_sha256=p['identity_sha256'],fit_pairs=len(rows['train']),validation_pairs=len(rows['validation']),
                fit_windows=fit_windows,validation_windows=val_windows,validation_index=p['validation'],result=result,
                Plus_data_used=False,new_rollouts=0,model_updates=0,shared_assets_written=False)
    write(out/'completed.json',review)
    print({k:v['accuracy'] for k,v in result.items()},flush=True)


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--freeze',action='store_true')
    freeze() if a.parse_args().freeze else run()
