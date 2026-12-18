import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
W = HERE.parent
SOURCE = W/'causal_approach/CPU_7551412'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def dump_rows(path, data):
    with Path(path).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def features(history):
    poses = np.array(history[-4:], dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 8 or not np.isfinite(poses).all():
        raise ValueError('expected a finite 8D proprioceptive observation')
    xyz = poses[:, :3] * 100
    width = (poses[:, 6] - poses[:, 7]) * 1000
    x = [width[-1], xyz[-1, 2], xyz[-1, 2] - min(xyz[:, 2]), width.max() - width[-1]]
    for lag in (1, 2, 3):
        prev = max(0, len(poses)-1-lag)
        delta = xyz[-1]-xyz[prev]
        x.extend([width[-1]-width[prev], delta[2], np.linalg.norm(delta[:2]), np.linalg.norm(delta)])
    return x


def probability(model, feature):
    value = model['bias']
    for tree in model['trees']:
        i = 0
        while True:
            col, cut, left, right, leaf = tree[i]
            if left == right:
                value += leaf
                break
            i = left if feature[col] <= cut else right
    return float(expit(value))


def export(model):
    trees = []
    for group in model._predictors:
        nodes = group[0].nodes
        trees.append([[int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right']),float(n['value'])] for n in nodes])
    return dict(bias=float(model._baseline_prediction.item()), trees=trees)


def decision(ticks, scores, onset, threshold):
    if onset is None:
        return None
    valid = ticks[(ticks >= onset) & (scores >= threshold)]
    return int(valid[0]) if len(valid) else None


def clock(ticks, onset, delay):
    return None if onset is None or onset+delay > ticks[-1] else onset+delay


def summary(records):
    deltas = [d-y for d,y in records if d is not None and y is not None]
    lat = [v for v in deltas if v >= 0]
    return dict(n=len(records), early=sum(v<0 for v in deltas), timely=sum(0<=v<=32 for v in deltas),
                late=sum(v>32 for v in deltas), abstain=sum(d is None for d,y in records),
                without_event=sum(d is not None and y is None for d,y in records),
                median_delay_if_after=float(np.median(lat)) if lat else None)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    labels = {(int(r['task']), int(r['episode'])):r for r in rows(W/'gate_visual_recovery/results/clean_cutoff.csv')}
    records = []
    provenance = {}
    for task in range(10):
        path = SOURCE/f'task_{task}.json'
        provenance[str(path)] = sha(path)
        assert provenance[str(path)] == json.loads((SOURCE/f'receipt_{task}.json').read_text())['sha256']
        rr = json.loads(path.read_text())
        ids = [r['episode'] for r in rr if r['split']=='train']
        ids.sort(key=lambda e:hashlib.sha256(f'first-acquisition:{e}'.encode()).digest())
        cal = set(ids[:(len(ids)+3)//4])
        for r in rr:
            e = r['episode']
            label = labels[task,e]
            obs = r['observations']
            x = np.array([features(obs[max(0,k-3):k+1]) for k in range(len(obs))])
            records.append(dict(task=task, episode=e, group='cal' if e in cal else r['split'],
                                onset=int(label['trigger']) if label['trigger'] else None,
                                y=int(label['confirmed']), ticks=8*np.arange(len(x)), x=x))
    train = [r for r in records if r['group']=='train']
    X,Y,weights = [],[],[]
    for r in train:
        if r['onset'] is None:
            continue
        ticks = r['ticks']
        keep = (ticks>=r['onset']) & (ticks<=r['y']+32)
        if keep.any():
            X.extend(r['x'][keep]); Y.extend(ticks[keep]>=r['y']); weights.extend([1/keep.sum()]*keep.sum())
    w = np.array(weights)
    model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=9, l2_regularization=2,
        learning_rate=.08, random_state=7, early_stopping=False).fit(np.array(X),Y,sample_weight=w/w.mean())
    portable = export(model)
    for r in records:
        r['scores'] = model.predict_proba(r['x'])[:,1]
        np.testing.assert_allclose([probability(portable,x) for x in r['x']], r['scores'], atol=1e-12,rtol=0)
    def pick(r, method, level):
        if method=='observed':
            return decision(r['ticks'],r['scores'],r['onset'],level)
        return clock(r['ticks'],r['onset'],level)
    calibrate = [r for r in records if r['group']=='cal']
    def key(method,level):
        pairs = [(pick(r,method,level),r['y']) for r in calibrate]
        m = summary(pairs)
        return (m['early'] <= .05*len(pairs), m['timely'], -m['early'],
                -sum(d-y for d,y in pairs if d is not None and 0<=d-y<=32),level)
    threshold = max(np.r_[np.linspace(.01,.99,99),1.0],key=lambda level:key('observed',level))
    delay = max(range(0,193,8),key=lambda level:key('clock',level))
    settings = dict(observed=float(threshold),calibrated_clock=delay,fixed24=24)
    portable.update(settings=settings, code_sha256=sha(__file__),protocol_sha256=sha(HERE/'protocol.md'),sources=provenance,
                    labels_sha256=sha(W/'gate_visual_recovery/results/clean_cutoff.csv'))
    (HERE/'detector.json').write_text(json.dumps(portable,separators=(',',':')))
    table=[];metrics={}
    for group in ('train','cal','validation'):
        part = [r for r in records if r['group']==group]
        metrics[group]={}
        for name,level in settings.items():
            pairs=[]
            for r in part:
                d=pick(r,name,level);pairs.append((d,r['y']))
                table.append(dict(group=group,task=r['task'],episode=r['episode'],onset=r['onset'],truth=r['y'],method=name,first=d))
            metrics[group][name]=summary(pairs)
    dump_rows(HERE/'clean_episodes.csv',table)
    receipt=dict(metrics=metrics,settings=settings,detector=sha(HERE/'detector.json'),windows=len(Y),fit_episodes=len(train))
    (HERE/'clean_verified.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
