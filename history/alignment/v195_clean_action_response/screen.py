"""Test whether proposed commands add information about clean physical object response."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
SOURCE = ROOT/'alignment/v170_clean_motion_presence/plan.json'
SPLIT = ROOT/'dataset_split_v3.json'
PLAN = BASE/'plan.json'
HORIZON = 8


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    dataset, source = read(SPLIT), read(SOURCE)
    assert source['original_clean_only'] and source['policy_updates']==0
    fixed = {row['episode_index']: row for row in dataset['episodes']}
    clean = {}
    source_paths = {int(Path(f).stem.split('_')[1]): (f,h) for f,h in source['sources'].items()
                    if Path(f).name.startswith('episode_')}
    for partition,rows in source['rows'].items():
        episodes = {row['window']['episode_index'] for row in rows}
        clean[partition] = sorted(episodes)
        assert all(fixed[ep]['split']==partition for ep in episodes) and episodes <= source_paths.keys()
    assert not set(clean['train']) & set(clean['validation'])
    assert list(map(len,source['rows'].values())) == [3942,876]
    p = dict(utc=now(), source_identity=source['identity_sha256'], clean_only=True, episode_membership=clean,
             horizon=HORIZON, action_swap='one closest different training demonstration; same task and object; only pre-action covariates',
             primary='episode-macro metric displacement error on actual moving windows, actual commands versus state-only and matched swapped commands',
             sources={str(f):sha(f) for f in (Path(__file__),SPLIT,SOURCE,BASE/'SCREEN_CPU.sbatch')})
    p['identity_sha256']=digest(p)
    write(PLAN,p)


def samples(data,labels,episode_paths,partition,objects):
    from scipy.spatial.transform import Rotation
    from v128_clean_motion_prior.retrieval import motion, pose, read_episode

    info = {row['episode_index']:row for row in data['episodes']}
    local = SimpleNamespace(root=ROOT/'phase1/assets'/data['repo_id'])
    episode_data = {}
    contexts, controls, commands, labels3d, moving, keys = [], [], [], [], [], []
    for item in labels:
        win = item['window']
        episode, frame, task = (win[k] for k in ('episode_index','frame','task_index'))
        spec = info[episode]
        assert spec['split']==partition==win['split'] and spec['task_index']==task
        if episode not in episode_data:
            path, expected = episode_paths[episode]
            assert sha(path)==expected
            trace = read(path)
            assert trace['episode']==episode and trace['split']==partition
            state, action = read_episode(local,spec)
            episode_data[episode] = (state,action,{r['frame']:r for r in trace['rows']})
        state, action, evidence = episode_data[episode]
        name = item['object']
        start, end = (evidence[frame+d] for d in (0,HORIZON))
        for r in (start,end):
            assert r['pose_ok'] and all(r['views'][name][view]['accepted'] for view in ('image','wrist_image'))
        assert frame+HORIZON < len(state)
        observed = state[frame]
        rotation = Rotation.from_rotvec(observed[3:6]).inv()
        initial_xyz, final_xyz = (np.array(r['replay_object_xyz'][name]) for r in (start,end))
        np.testing.assert_allclose(final_xyz-initial_xyz,item['world_delta'],rtol=0,atol=1e-12)
        body_rel = rotation.apply(initial_xyz-observed[:3])
        history = motion(observed[None],state[max(0,frame-HORIZON)][None])[0]
        numeric = np.r_[pose(observed[None])[0],history,body_rel,np.log1p(frame)]
        context = np.r_[np.eye(10)[task],np.eye(len(objects))[objects[name]],numeric]
        recorded = action[frame:frame+HORIZON].copy()
        assert len(recorded)==HORIZON and np.isfinite(recorded).all()
        contexts.append(context)
        controls.append(numeric)
        commands.append(recorded)
        labels3d.append(rotation.apply(final_xyz-initial_xyz))
        moving.append(item['moves'])
        keys.append((episode,frame,task,name))
    return dict(context=np.stack(contexts),control=np.stack(controls),actions=np.stack(commands),target=np.stack(labels3d),
                moving=np.asarray(moving),keys=keys)


def command_features(action):
    return np.column_stack((action.reshape(len(action),-1),action[:,:4,:].mean(axis=1),action[:,4:,:].mean(axis=1)))


def ridge(x,y,z):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),.003)
    x,z = (np.column_stack((np.ones(len(v)),(v-center)/scale)) for v in (x,z))
    penalty = .01*len(x)*np.eye(x.shape[1])
    penalty[0,0] = 0
    return z @ np.linalg.solve(x.T@x+penalty,x.T@y)


def matching(train,holdout):
    index = {}
    for i,(_,_,task,name) in enumerate(train['keys']):
        index.setdefault((task,name),[]).append(i)
    scale=np.maximum(train['control'].std(axis=0),.005)
    donors, distances = [], []
    for key,control in zip(holdout['keys'],holdout['control'],strict=True):
        episode,frame,task,name=key
        pool=np.asarray(index[(task,name)])
        assert len(pool) and all(train['keys'][i][0]!=episode for i in pool)
        delta=((train['control'][pool]-control)/scale)**2
        nearest=int(delta.mean(axis=1).argmin())
        donors.append(pool[nearest])
        distances.append(float(delta[nearest].mean()**.5))
    return donors,distances


def score(holdout,predictions):
    result={}
    episodes=np.asarray([r[0] for r in holdout['keys']])
    n_rng=np.random.default_rng(19500)
    for phase,mask in [('moving',holdout['moving']),('static',~holdout['moving'])]:
        rows={}
        selected=np.unique(episodes[mask])
        for name,pred in predictions.items():
            error=np.linalg.norm(pred-holdout['target'],axis=1)
            rows[name]=np.asarray([error[(episodes==eid)&mask].mean() for eid in selected])
        boot=n_rng.integers(0,len(selected),size=(10000,len(selected)))
        contrast={}
        for control in ('state_only','swapped_train_actions'):
            diff=rows['actual_actions']-rows[control]
            contrast[control]=dict(delta_m=float(diff.mean()),episode_bootstrap_95_m=np.quantile(diff[boot].mean(axis=1),[.025,.975]).tolist())
        result[phase]=dict(windows=int(mask.sum()),episodes=len(selected),error_m={k:float(v.mean()) for k,v in rows.items()},contrast=contrast)
    return result


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    plan=read(PLAN)
    assert all(sha(p)==h for p,h in plan['sources'].items()) and plan['clean_only']
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    source=read(SOURCE)
    objects={name:i for i,name in enumerate(sorted({r['object'] for r in source['rows']['train']}))}
    episodes={int(Path(f).stem.split('_')[1]):(f,h) for f,h in source['sources'].items() if Path(f).name.startswith('episode_')}
    data=read(SPLIT)
    train,holdout=(samples(data,source['rows'][key],episodes,key,objects) for key in ('train','validation'))
    assert set(plan['episode_membership']['train'])=={r[0] for r in train['keys']}
    assert set(plan['episode_membership']['validation'])=={r[0] for r in holdout['keys']}
    donors,distance=matching(train,holdout)
    t,v=train['context'],holdout['context']
    target=train['target']
    action=lambda c,a:np.column_stack((c,command_features(a)))
    expanded=action(t,train['actions'])
    preds=dict(state_only=ridge(t,target,v),actual_actions=ridge(expanded,target,action(v,holdout['actions'])),
               swapped_train_actions=ridge(expanded,target,action(v,train['actions'][donors])))
    summary=score(holdout,preds)
    dest=BASE/'completed.json'
    assert not dest.exists()
    rows=[dict(window=k,moving=bool(holdout['moving'][i]),target=holdout['target'][i].tolist(),
               donor=train['keys'][donors[i]],donor_pose_distance=distance[i],
               predicted={name:array[i].tolist() for name,array in preds.items()}) for i,k in enumerate(holdout['keys'])]
    write(dest,dict(utc=now(),job=os.environ.get('SLURM_JOB_ID'),plan=plan['identity_sha256'],clean_only=True,
                    privileged_current_registered_coordinates=True,causal_effect_claim=False,new_policy_updates=0,new_rollouts=0,
                    results=summary,rows=rows))
    print(summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
