"""Fit and test a pre-closure spatial alignment using original clean splits."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..local_grasp_likelihood.geometry import fit, predict, target_density
from ..residual_goal_readout import extract as source
from ..scene_visual.vision import features
from .extract import HERE, LOCK, locked


ARMS = ('initial_only', 'current_old_head', 'current_aligned_head')
FOLDS = 5
MIN_GAIN = .05
MAX_VALIDATION_ALERTS = 5
THRESHOLD_QUANTILE = .97
FLOOR_METERS = .01


def fit_head(points, sampled, positions):
    labels = target_density(points, positions)
    prior = labels.mean(0)
    return dict(prior=prior.tolist(), dino=fit(sampled, labels, prior))


def position(sample, points, head):
    return predict(sample, np.asarray(head['prior']), head['dino']) @ points


def load(task):
    proof, = [p for p in HERE.glob(f'task_{task}_GPU_*/verified.json') if read(p)['lock']==sha(LOCK)]
    result = read(proof)
    assert result['task'] == task and result['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == digest for p,digest in result['sources'].items())
    assert all(sha(proof.with_name(p)) == digest for p,digest in result['assets'].items())
    rows = read(proof.with_name('rows.json'))
    with np.load(proof.with_name('grids.npz'),allow_pickle=False) as arrays:
        grids = arrays['grids']
    assert len(rows) == result['accepted'] and grids.shape[1:] == (2,14,14,32)
    assert np.isfinite(grids).all() and grids.dtype == np.float16
    return rows, grids, proof, result['rejected']


def fit_task(task, rows, grids, cameras, scene):
    results, heads = [], {}
    for old in scene:
        role = old['name']
        selected = [r for r in rows if r['role']==role]
        if not selected:
            continue
        assert not old['fixed']
        points = np.asarray(old['points'])
        y = np.array([r['current']['targets'][role] for r in selected])
        observation = np.array([features(grids[r['current_grid']],np.asarray(r['current']['pose']),cameras,points)
                                for r in selected])
        first = np.array([features(grids[r['first_grid']],np.asarray(r['first']['pose']),cameras,points)
                          for r in selected])
        train = np.array([r['split']=='train' for r in selected])
        ids = np.array([r['episode'] for r in selected])
        episodes = np.unique(ids[train])
        assert not set(ids[train]) & set(ids[~train])
        assert len(episodes) >= FOLDS, (task, role, len(episodes))
        initial = np.stack([position(x,points,old) for x in first])
        frozen = np.stack([position(x,points,old) for x in observation])
        aligned = np.empty_like(frozen)
        for held in np.array_split(episodes,FOLDS):
            held_rows = train & np.isin(ids,held)
            support = train & ~held_rows
            head = fit_head(points,observation[support],y[support])
            aligned[held_rows] = [position(x,points,head) for x in observation[held_rows]]
        final = fit_head(points,observation[train],y[train])
        if (~train).any():
            aligned[~train] = [position(x,points,final) for x in observation[~train]]
        heads[role] = dict(final, points=points.tolist(), train_episodes=len(episodes), train_grasps=int(train.sum()))
        for i, r in enumerate(selected):
            guesses = {arm:arr[i] for arm,arr in zip(ARMS,(initial,frozen,aligned),strict=True)}
            results.append(dict(task=task,role=role,episode=r['episode'],split=r['split'],tick=r['tick'],
                center_shift_m=float(np.linalg.norm(y[i,:2]-np.asarray(r['first']['targets'][role])[:2])),
                errors_m={arm:float(np.linalg.norm(p[:2]-y[i,:2])) for arm,p in guesses.items()},
                change_m={arm:float(np.linalg.norm(p[:2]-initial[i,:2])) for arm,p in guesses.items()},
                estimates={arm:p.tolist() for arm,p in guesses.items()}))
    assert len(results)==len(rows)
    return heads,results


def grouped(rows):
    episodes = defaultdict(list)
    for row in rows:
        episodes[row['episode']].append(row)
    return episodes


def metrics(outcomes, episodes, excluded=()):
    training = grouped(r for r in outcomes if r['split']=='train')
    validation = grouped(r for r in outcomes if r['split']=='validation')
    assert not training.keys() & validation.keys()
    combined, thresholds = {}, {}
    for arm in ARMS:
        maximum = [max(r['change_m'][arm] for r in rows) for rows in training.values()]
        cutoff = max(FLOOR_METERS,float(np.quantile(maximum,THRESHOLD_QUANTILE,method='higher')))
        values = [np.mean([r['errors_m'][arm] for r in rows]) for rows in validation.values()]
        alerts = sorted(e for e,rows in validation.items() if max(r['change_m'][arm] for r in rows)>cutoff)
        thresholds[arm] = cutoff
        combined[arm] = dict(mean_cm=float(100*np.mean(values)), threshold_m=cutoff, alerted_episodes=alerts)
    old, new = [combined[arm]['mean_cm'] for arm in ARMS[1:]]
    gain = (old-new)/old
    abstained = {r['episode'] for r in excluded if r['split']=='validation'
                 and r['reason']=='no_unique_open_gripper_deadline'}
    unverified = {r['episode'] for r in excluded if r['split']=='validation'
                  and r['reason']!='no_unique_open_gripper_deadline'}
    assert not (abstained & validation.keys())
    accounted = len(validation) + len(abstained)
    covered = (accounted==episodes['validation'] and not unverified
               and {r['task'] for r in outcomes if r['split']=='validation'}==set(range(10)))
    qualifies = covered and gain>=MIN_GAIN and len(combined[ARMS[2]]['alerted_episodes'])<=MAX_VALIDATION_ALERTS
    return dict(arms=combined, thresholds=thresholds, aligned_relative_error_reduction=gain,
                covered_episodes=dict(train=len(training),validation=len(validation)),
                accounted_validation=accounted, validation_no_deadline=sorted(abstained),
                validation_unverified=sorted(unverified), clean_coverage_valid=covered, qualifies=bool(qualifies))


def main():
    from ..grasp_offset_transfer.visual_fit import load_calibration

    lock = locked()
    scene, calibration = read(source.SCENE), load_calibration()
    outcomes, heads, proofs, excluded = [], {}, {}, []
    for t in range(10):
        rows,grids,proof,rejections = load(t)
        heads[str(t)], results = fit_task(t,rows,grids,calibration[t],scene[str(t)])
        outcomes.extend(results)
        proofs[str(proof)] = sha(proof)
        excluded.extend(dict(r,task=t) for r in rejections)
        print('Fitted original clean pre-closure task', t, len(rows),len(rejections),flush=True)
    scores = metrics(outcomes,lock['episodes'],excluded)
    write(HERE/'heads.json',dict(models=heads,thresholds=scores['thresholds']))
    write(HERE/'clean_fit_verified.json',dict(lock=sha(LOCK), source=sha(Path(__file__)), fit=scores,
          heads=sha(HERE/'heads.json'), proofs=proofs, episodes=lock['episodes'], rows=outcomes,
          excluded=excluded, plus_training_inputs=0, simulator_policy_scoring=0))
    print('Independent original clean readouts',scores,flush=True)


if __name__ == '__main__':
    main()
