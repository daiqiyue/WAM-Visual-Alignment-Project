"""Fit on original training episodes and independently compare with location-only controls."""

from collections import defaultdict
import subprocess
import sys

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import read

from .data import BASE, DIM, REGULARIZATION, checked, yx


def score_fit(x, weight):
    mass = weight / weight.sum()
    x = x.astype(np.float64)
    rms = np.maximum(np.sqrt(mass @ np.square(x)), .025)
    scaled = x / rms
    regularized = scaled.T @ (mass[:, None] * scaled) + REGULARIZATION*np.eye(x.shape[1])
    return np.linalg.solve(regularized, mass @ scaled) / rms


def geometry(task, camera, pos, neg):
    # Differences in local tile coordinates, conditional on task and camera.
    y, x = (yx.astype(np.float64) / 13).T
    features = np.stack((x, y, x*x, y*y, x*y),axis=-1)
    local = features[pos] - features[neg]
    return (np.eye(20)[2*task+camera, :, None] * local[:, None, :]).reshape(len(pos), -1)


def weight_by_episode(episodes, impact):
    unique, inverse = np.unique(episodes, return_inverse=True)
    return impact / np.bincount(inverse, weights=impact, minlength=len(unique))[inverse]


def read_pairs(plan, partition, job, node):
    split = plan['rows'][partition]
    receipt = BASE/f'GPU_{job}_{partition}'/'completed.json'
    evidence = read(receipt)
    assert evidence['job'] == job and evidence['node'] == node and evidence['plan'] == plan['identity_sha256']
    assert evidence['row_sha'] == digest(split) and evidence['split'] == partition
    assert evidence['actual_first_reader_verified'] and evidence['original_clean_only'] and evidence['weights_unchanged']
    assert evidence['policy_updates'] == evidence['new_rollouts'] == 0
    assert sha(evidence['archive']) == evidence['sha256']
    with np.load(evidence['archive'], allow_pickle=False) as source:
        data = {k:v for k,v in source.items()}
    expected = [(i,int(camera),int(p),int(n),area) for i,unit in enumerate(split)
                for camera,pairs in unit['pairs'].items() for p,n,area in pairs]
    labels = np.asarray(expected)
    np.testing.assert_array_equal(data['coordinates'],labels[:,:4])
    assert data['features'].shape == data['shifted'].shape == (len(labels), DIM)
    assert np.isfinite(data['features']).all() and np.isfinite(data['shifted']).all()
    window, camera, pos, neg = data['coordinates'].T
    task = np.asarray([split[i]['window']['task_index'] for i in window])
    episode = np.asarray([split[i]['window']['episode_index'] for i in window])
    return dict(visual=data['features'], shifted=data['shifted'], geometry=geometry(task,camera,pos,neg),
                episode=episode, camera=camera, task=task, weight=weight_by_episode(episode,labels[:,4]),
                receipt={str(receipt):sha(receipt),evidence['archive']:evidence['sha256']})


def paired_scores(scores, episode, weight):
    values = defaultdict(list)
    for e in sorted(set(episode)):
        chosen = episode == e
        w = weight[chosen]
        for name, score in scores.items():
            values[name].append(float(np.average(np.where(score[chosen]==0, .5, score[chosen]>0), weights=w)))
    draws = np.random.default_rng(204).integers(0,len(values['geometry']),size=(10_000,len(values['geometry'])))
    bands = {}
    for label in ('geometry','shifted'):
        effect = np.asarray(values['geometry_and_visual']) - np.asarray(values[label])
        bands[label] = dict(difference=float(effect.mean()), episode95=np.quantile(effect[draws].mean(axis=1),[.025,.975]).tolist())
    return dict(wins={k:float(np.mean(v)) for k,v in values.items()}, paired_against_combined=bands)


def self_test():
    x = np.array([[1.,-1.],[-1.,2.],[1.,3.],[-1.,4.]])
    w = np.array([.5,.5,.25,.75])
    result = score_fit(x,w)
    assert np.isfinite(result).all()
    assert geometry(np.array([0,1]), np.array([1,0]), np.array([0,25]), np.array([1,24])).shape == (2,100)
    np.testing.assert_allclose(weight_by_episode(np.array([1,1,2]),np.array([2.,6.,2.])),[.25,.75,1.])


def run(array):
    self_test()
    plan = checked()
    records = subprocess.check_output(['sacct','-X','-j',array,'-n','-P','-o','JobIDRaw,JobID,State,ExitCode,NodeList'],text=True)
    jobs = {}
    for line in records.splitlines():
        raw, key, state, code, node = line.split('|')
        if not key.startswith(array+'_'):
            continue
        assert state=='COMPLETED' and code=='0:0'
        jobs[int(key.split('_')[1])] = raw,node
    assert set(jobs)=={0,1}
    train, val = (read_pairs(plan,part,*jobs[i]) for i,part in enumerate(('train','validation')))
    assert not set(train['episode']) & set(val['episode'])
    x = np.concatenate((train['geometry'],train['visual']),axis=1)
    b = score_fit(train['geometry'],train['weight'])
    fit = score_fit(x,train['weight'])
    n = train['geometry'].shape[1]
    g = val['geometry'] @ fit[:n]
    predict = dict(geometry=val['geometry']@b, geometry_and_visual=g+val['visual']@fit[n:],
                   shifted=g+val['shifted']@fit[n:])
    overall = paired_scores(predict,val['episode'],val['weight'])
    by_camera = {}
    for camera in (0,1):
        select = val['camera'] == camera
        by_camera[camera] = paired_scores({k:v[select] for k,v in predict.items()},val['episode'][select],val['weight'][select])
    primary = overall['paired_against_combined']
    gate = bool(primary['geometry']['difference'] >= .03 and primary['geometry']['episode95'][0]>0
                and primary['shifted']['episode95'][0]>0)
    model = BASE/'frozen_readout.npz'
    assert not model.exists()
    np.savez(model, coefficients=fit, geometry_only=b)
    report = dict(utc=now(), plan=plan['identity_sha256'], jobs=jobs, original_clean_only=True,
                  frozen_readout_sha256=sha(model), verified_sources={**train['receipt'],**val['receipt']},
                  coverage=plan['coverage'], overall=overall, by_camera=by_camera, qualify_gradient=gate,
                  policy_updates=0,new_rollouts=0)
    write(BASE/'verified.json', report)
    print(overall, 'policy-gradient qualification gate',gate, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
