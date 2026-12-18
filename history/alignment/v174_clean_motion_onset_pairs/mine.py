"""Match clean motion onset against still windows with the same task and object."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, digest, now, sha, write
from v166_clean_object_motion_readout.probe import corroborated, read
from v170_clean_motion_presence.probe import PLAN as SOURCE, sources as receipts


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
SPLIT = ROOT/'dataset_split_v3.json'
HORIZON = 8
LIMITS = np.array([.03,.25,.006,.04,36.,36.,.08,.03])
FIELDS = ('eef_m','orientation_rad','aperture_m','object_m','external_px','wrist_px','episode_phase','previous_eef_delta_m')
REFERENCE_COVERAGE = {'train': (40,4), 'validation': (12,3)}


def candidates(episode, spec, state):
    frames = {v['frame']:v for v in episode['rows']}
    names = sorted(next(iter(frames.values()))['views'])
    for name in names:
        good = {t:r for t,r in frames.items() if corroborated(r,name)}
        for t, center in sorted(good.items()):
            if t-HORIZON not in good or t+HORIZON not in good:
                continue
            past, cur, future = (np.asarray(good[i]['replay_object_xyz'][name]) for i in (t-HORIZON,t,t+HORIZON))
            past_motion = float(np.linalg.norm(cur-past)); future_motion = float(np.linalg.norm(future-cur))
            # Exclude continued motion and an ambiguous future displacement band.
            if past_motion>.01 or .01<future_motion<.02:
                continue
            xyz = state[t][:3]; past_xyz = state[t-HORIZON][:3]
            views = center['views'][name]
            yield dict(window=dict(episode_index=spec['episode_index'],task_index=spec['task_index'],split=spec['split'],frame=t),
                       object=name, pose=state[t].tolist(), object_xyz=cur.tolist(),
                       centers=[views[k]['simulated_silhouette_center_px'] for k in ('image','wrist_image')],
                       recent_eef=(xyz-past_xyz).tolist(), phase=t/(spec['length']-1),
                       previous_displacement_m=past_motion, label_displacement_m=future_motion, onset=future_motion>=.02)


def identity(row):
    return tuple(row['window'][k] for k in ('episode_index','frame'))+(row['object'],)


def matching(onsets,targets):
    """Fixed calipers in current geometry and observed history only."""
    def column(rows,key):
        return np.asarray([r[key] for r in rows],dtype=np.float64)

    right_pose=column(targets,'pose'); rot = Rotation.from_rotvec(right_pose[:,3:6]); centers=column(targets,'centers')
    xyz=column(targets,'object_xyz'); phase=column(targets,'phase'); recent=column(targets,'recent_eef')
    found=[]
    for i,a in enumerate(onsets):
        pose=np.asarray(a['pose']); selected = np.column_stack((
            np.linalg.norm(right_pose[:,:3]-pose[:3],axis=1),
            (Rotation.from_rotvec(pose[3:6]).inv()*rot).magnitude(),
            np.abs(right_pose[:,6:]-pose[6:]).max(axis=1),
            np.linalg.norm(xyz-np.asarray(a['object_xyz']),axis=1),
            np.linalg.norm(centers[:,0]-a['centers'][0],axis=1),
            np.linalg.norm(centers[:,1]-a['centers'][1],axis=1),
            np.abs(phase-a['phase']),np.linalg.norm(recent-a['recent_eef'],axis=1)))
        for j in np.where((selected<=LIMITS).all(axis=1))[0]:
            # Same episode is preferred only to break otherwise-identical distances.
            d=selected[j]; score=float((d/LIMITS)@(d/LIMITS))
            found.append((score,a['window']['episode_index']!=targets[j]['window']['episode_index'],identity(a),identity(targets[j]),i,j,d.tolist()))
    return sorted(found)


def optimum(edges):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    if not edges:
        return []
    constrained = set()
    for _,_,a,b,_,_,_ in edges:
        constrained.update((('scene',*a[:2]),('scene',*b[:2]),('episode',a[0])))
    idx={key:i for i,key in enumerate(sorted(constrained))}
    matrix=lil_matrix((len(idx),len(edges)),dtype=np.float64)
    for j,(_,_,a,b,_,_,_) in enumerate(edges):
        for key in (('scene',*a[:2]),('scene',*b[:2]),('episode',a[0])):
            matrix[idx[key],j]=1.
    limit=np.asarray([2. if key[0]=='episode' else 1. for key in sorted(idx)])
    # Each edge has eight normalized distances at most one. One extra pair
    # is therefore always worth more than the total distance of an assignment.
    cost=np.array([x[0]+1e-7*x[1] for x in edges])-9.*(len(edges)+1)
    fit=milp(c=cost,integrality=np.ones(len(edges)),bounds=Bounds(0.,1.),
             constraints=LinearConstraint(matrix.tocsr(),0.,limit),options={'mip_rel_gap':0.})
    assert fit.success and np.all(np.abs(fit.x-np.round(fit.x))<1e-5)
    return [edge for edge,keep in zip(edges,np.rint(fit.x).astype(bool),strict=True) if keep]


def pair(rows):
    groups=defaultdict(lambda:([],[]))
    for r in rows:
        groups[(r['window']['task_index'],r['object'])][bool(r['onset'])].append(r)
    edges=[]
    for _,(target,onsets) in sorted(groups.items()):
        if target and onsets:
            edges.extend((score,tie,aid,bid,onsets[i],target[j],d)
                         for score,tie,aid,bid,i,j,d in matching(onsets,target))
    selected=[]
    for _,_,a_id,b_id,a,b,d in optimum(edges):
        reverse=digest([174,*a_id,*b_id])[:1] in '01234567'
        first,second=(b,a) if reverse else (a,b)
        selected.append(dict(first=first,second=second,second_onset=reverse,match=dict(zip(FIELDS,d,strict=True))))
    windows=[identity(x[k])[:2] for x in selected for k in ('first','second')]
    assert len(windows)==len(set(windows))
    return selected,len(edges)


def measure(pairs):
    return dict(pairs=len(pairs), positive_episodes=len({(p['second'] if p['second_onset'] else p['first'])['window']['episode_index'] for p in pairs}),
                within_episode=sum(p['first']['window']['episode_index']==p['second']['window']['episode_index'] for p in pairs),
                tasks=sorted({p['first']['window']['task_index'] for p in pairs}),
                median={k:float(np.median([p['match'][k] for p in pairs])) for k in FIELDS} if pairs else {})


def scan(save):
    import pandas as pd
    import subprocess

    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    source=read(SOURCE); assert source['original_clean_only'] and all(sha(p)==h for p,h in source['sources'].items())
    split=read(SPLIT); specs={r['episode_index']:r for r in split['episodes']}
    droot=ROOT/'phase1/assets'/split['repo_id']/'data/chunk-000'; files=[Path(__file__),BASE/'probe.py',BASE/'audit.py',SOURCE,SPLIT,
           ROOT/'alignment/v171_same_scene_object_motion/probe.py']
    options={'train':[],'validation':[]}; observed=set()
    shard_paths,_=receipts()
    for group,receipt in sorted(shard_paths.items()):
        data=read(receipt);job=data['job']
        state=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True).splitlines()
        assert state.count(f'{job}|COMPLETED|0:0')==1
        assert data['original_clean_only'] and data['no_training'] and data['novel_policy_rollouts']==0
        files.append(receipt)
        for row in data['results']:
            ep=row['episode']; spec=specs[ep]; source_file=receipt.parent/f'episode_{ep}.json'
            assert sha(source_file)==row['sha256'] and ep not in observed; observed.add(ep)
            original=droot/f'episode_{ep:06d}.parquet'; pose_table=pd.read_parquet(original,columns=['observation.state','frame_index','episode_index'])
            pose=np.stack(pose_table['observation.state']); guide=read(source_file)
            assert len(pose)==spec['length'] and np.isfinite(pose).all() and pose.shape[1]==8
            assert np.array_equal(pose_table['frame_index'].to_numpy(),np.arange(len(pose))) and (pose_table['episode_index']==ep).all()
            assert spec['split']==guide['split'] and group==f"t{spec['task_index']:02d}"
            files.extend((source_file,original)); options[spec['split']].extend(candidates(guide,spec,pose))
    result={};metrics={}
    for k,rows in options.items():
        pairs,n=pair(rows);result[k]=pairs;stats=measure(pairs)
        stats.update(eligible_pairs_before_unique_matching=n,onset_windows=sum(r['onset'] for r in rows),still_windows=sum(not r['onset'] for r in rows))
        metrics[k]=stats
    admission=all(metrics[k]['positive_episodes']>=m and len(metrics[k]['tasks'])>=t for k,(m,t) in REFERENCE_COVERAGE.items())
    print(dict(metrics=metrics,admission=admission),flush=True)
    if save:
        plan=dict(utc=now(),reference_coverage={k:list(v) for k,v in REFERENCE_COVERAGE.items()},limits=dict(zip(FIELDS,LIMITS.tolist(),strict=True)),
                  coverage_reference_met=admission,rows=result,metrics=metrics,original_clean_only=True,sources={str(f):sha(f) for f in files})
        plan['identity_sha256']=digest(plan);write(PLAN,plan)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--write',action='store_true');scan(parser.parse_args().write)
