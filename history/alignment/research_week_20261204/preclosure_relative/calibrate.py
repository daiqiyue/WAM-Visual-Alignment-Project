"""Calibrate a donor-relative checkpoint score on original clean demonstrations."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..camera_geometry_gate.qualify import read, sha, write
from ..preclosure_reobserve.extract import HERE as PRE, LOCK as CLEAN
from ..preclosure_reobserve.fit import load
from ..residual_goal_readout import extract as scene_data
from ..scene_registered_demo.run import displacement
from ..scene_visual.vision import estimate


HERE = Path(__file__).resolve().parent
LOCK = HERE/'clean_lock.json'
FIT = PRE/'clean_fit_verified.json'
BANK = PRE.parent/'scene_visual/bank_7557976'
ARMS = ('tracking_only','relative_original','relative_aligned')
FLOOR_METERS = .01
QUANTILE = .97
FOLDS = 5


def freeze():
    clean, previous = read(CLEAN), read(FIT)
    assert clean['plus_training_inputs']==previous['plus_training_inputs']==0
    assert previous['simulator_policy_scoring']==0 and previous['lock']==sha(CLEAN)
    assert clean['episodes']=={'train':308,'validation':70}
    files = [Path(__file__), HERE/'protocol.md', HERE/'CALIBRATE.sbatch', CLEAN, FIT,
             PRE/'heads.json', scene_data.SCENE, scene_data.POSE]
    assert sha(PRE/'heads.json')==previous['heads']
    for t in range(10):
        proof, = PRE.glob(f'task_{t}_GPU_*/verified.json')
        files.extend([proof, proof.with_name('rows.json'), proof.with_name('grids.npz')])
        p = BANK/f'task_{t}'/'verified.json'
        assert read(p)['bank']==sha(p.with_name('library.npz'))
        files.extend([p,p.with_name('library.npz')])
    write(LOCK,dict(sources={str(p):sha(p) for p in files},episodes=clean['episodes'],
                    quantile=QUANTILE,floor_m=FLOOR_METERS,folds=FOLDS,plus_training_inputs=0))


def checked():
    plan=read(LOCK)
    assert plan['plus_training_inputs']==0
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    return plan


def donor_index(poses, points, u, observed, allowed):
    delta = (observed-u[:3]) - (points-poses[:,None,:3])
    translation = (delta**2).sum(axis=2).mean(axis=1)
    angle = (Rotation.from_rotvec(u[3:6])*Rotation.from_rotvec(poses[:,3:6]).inv()).magnitude()
    cost = np.where(allowed,translation+(.1*angle)**2,np.inf)
    assert np.isfinite(cost).any()
    return int(cost.argmin())


def errors(wrist, planned_wrist, planned_target, old, aligned, physical):
    tracking = planned_wrist[:2]-wrist[:2]
    planned = planned_target[:2]
    rv = dict(tracking_only=tracking,relative_original=tracking+old[:2]-planned,
              relative_aligned=tracking+aligned[:2]-planned)
    truth = tracking+physical[:2]-planned
    return ({k:float(np.linalg.norm(v)) for k,v in rv.items()},
            {k:float(np.linalg.norm(v-truth)) for k,v in rv.items()}, float(np.linalg.norm(truth)))


def task(t, cameras, model, predicted):
    rows, grids, _, _ = load(t)
    table = defaultdict(list)
    for r in rows:
        table[r['episode']].append(r)
    p = BANK/f'task_{t}'/'library.npz'
    source = read(p.with_name('verified.json'))
    assert [o['name'] for o in model]==source['names']
    bank = source['train_ids']
    with np.load(p,allow_pickle=False) as data:
        donor_poses = [data[f'e{e}_pose'] for e in bank]
        geometries = np.array([data[f'e{e}_points'] for e in bank])
    initial = np.array([d[0] for d in donor_poses])
    ids = np.array(bank)
    folds = {int(e):f for f,group in enumerate(np.array_split(np.sort(ids),FOLDS)) for e in group}
    columns = {o['name']:i for i,o in enumerate(model)}
    aligned_rows = {}
    for e, group in table.items():
        ordinals = Counter()
        for r in sorted(group,key=lambda x:x['tick']):
            role = r['role']
            aligned_rows[e,role,ordinals[role]]=r
            ordinals[role]+=1
    values, missing = [], []
    for e, group in table.items():
        first = group[0]['first']
        split = group[0]['split']
        start = np.array(first['pose'])
        landmarks = estimate(grids[group[0]['first_grid']],start,cameras,model,'dino')
        if split=='train':
            available = np.array([folds[d]!=folds[e] for d in bank])
        else:
            assert e not in folds
            available = np.ones(len(bank),dtype=bool)
        i = donor_index(initial,geometries,start,landmarks,available)
        d = bank[i]
        assert d!=e
        poses = donor_poses[i]
        shift = displacement(poses[:,:3],np.vstack([poses[0,:3],geometries[i]]),
                             np.vstack([start[:3],landmarks]))
        ordinals = Counter()
        for r in sorted(group,key=lambda x:x['tick']):
            role = r['role']
            k = r['tick']
            donor = aligned_rows.get((d,role,ordinals[role]))
            ordinals[role]+=1
            if donor is None:
                missing.append(dict(episode=e,split=split,task=t,role=role,tick=k,donor=d))
                continue
            j = donor['tick']
            prior_motion = np.array(donor['current']['targets'][role]) - np.array(donor['first']['targets'][role])
            planned_target = landmarks[columns[role]] + prior_motion
            planned_wrist = poses[j,:3]+shift[j]
            current = r['current']
            prediction = predicted[e,k,role]
            assert prediction['split']==split and prediction['task']==t
            cues,error,truth = errors(np.array(current['pose']),planned_wrist,planned_target,
                 np.array(prediction['estimates']['current_old_head']),np.array(prediction['estimates']['current_aligned_head']),
                 np.array(current['targets'][role]))
            values.append(dict(episode=e,split=split,task=t,role=role,tick=k,donor=d,donor_tick=j,
                               cue_m=cues,errors_m=error,physical_error_m=truth,
                               planned_target=planned_target.tolist(),planned_wrist=planned_wrist.tolist()))
    return values,missing


def report(values,total_validation):
    by_split=defaultdict(lambda:defaultdict(list))
    for row in values:
        by_split[row['split']][row['episode']].append(row)
    train, hold = by_split['train'],by_split['validation']
    assert not train.keys() & hold.keys()
    result={}
    for a in ARMS:
        cut=max(FLOOR_METERS,float(np.quantile([max(r['cue_m'][a] for r in group)
                    for group in train.values()],QUANTILE,method='higher')))
        errors=[np.mean([r['errors_m'][a] for r in group]) for group in hold.values()]
        alerts=sorted(e for e,group in hold.items() if max(r['cue_m'][a] for r in group)>cut)
        result[a]=dict(cutoff_m=cut,heldout_error_cm=100*float(np.mean(errors)),alerted_episodes=alerts)
    reduction=1-result['relative_aligned']['heldout_error_cm']/result['tracking_only']['heldout_error_cm']
    task_ids={r['task'] for group in hold.values() for r in group}
    qualifies=(len(hold)/total_validation>=.9 and task_ids==set(range(10)) and reduction>=.05 and
               all(len(result[a]['alerted_episodes'])<=5 for a in ('tracking_only','relative_aligned')))
    return dict(arms=result,covered_episodes=dict(train=len(train),validation=len(hold)),
                validation_total=total_validation,measured_reduction=float(reduction),qualifies=bool(qualifies))


def main():
    from ..grasp_offset_transfer.visual_fit import load_calibration

    plan = checked()
    previous=read(FIT)
    source={(r['episode'],r['tick'],r['role']):r for r in previous['rows']}
    assert len(source)==len(previous['rows']) and previous['plus_training_inputs']==0
    scene,cameras=read(scene_data.SCENE),load_calibration()
    values,missing=[],[]
    for t in range(10):
        pairs,lost=task(t,cameras[t],scene[str(t)],source)
        values.extend(pairs)
        missing.extend(lost)
        print('Clean donor-relative pairs',t,len(pairs),len(lost),flush=True)
    assert len(values)+len(missing)==len(source)
    scores=report(values,plan['episodes']['validation'])
    write(HERE/'calibrated.json',dict(lock=sha(LOCK),fit=scores,rows=values,abstained=missing,
                                     plus_training_inputs=0,simulator_policy_scoring=0))
    print('Calibrated clean donor-relative scores:',scores,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','fit'))
    args=cli.parse_args()
    {'freeze':freeze,'fit':main}[args.mode]()
