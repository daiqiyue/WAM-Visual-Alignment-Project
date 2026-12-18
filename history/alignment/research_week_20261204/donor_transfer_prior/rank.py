"""Fit and evaluate a clean-only donor intercept with a geometry-matched control."""

import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE/'protocol.md'


def fit(groups, use_donor):
    field_names = list(groups[0]['candidates'][0]['features'])
    rows = [row for group in groups for row in group['candidates']]
    donor_ids = sorted({g['episode'] for g in groups} | {r['donor'] for r in rows})
    columns = {d:i for i,d in enumerate(donor_ids)}
    raw = np.array([[r['features'][k] for k in field_names] for r in rows])
    mean = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0),1e-8)
    n = len(field_names)
    differences, weights = [], []
    for group in groups:
        pairs = [(a,b) if a['success'] else (b,a) for a,b in combinations(group['candidates'],2)
                 if a['success']!=b['success']]
        for better,worse in pairs:
            features = np.array([(better['features'][k]-worse['features'][k])/s for k,s in zip(field_names,scale)])
            if use_donor:
                ids = np.zeros(len(columns))
                ids[columns[better['donor']]] = 1.
                ids[columns[worse['donor']]] = -1.
                features = np.r_[features,ids]
            differences.append(features)
            weights.append(1./len(pairs))
    samples, per_pair = np.asarray(differences), np.asarray(weights)
    queries = per_pair.sum()
    assert queries>0
    per_pair /= queries
    decay = np.full(samples.shape[1],.1)
    decay[n:] = 1./queries

    def objective(w):
        z = samples@w
        loss = per_pair@np.logaddexp(0.,-z) + decay@(w*w)
        derivative = -(samples.T@(per_pair*expit(-z))) + 2*decay*w
        return loss,derivative

    result = minimize(objective,np.zeros(samples.shape[1]),method='L-BFGS-B',jac=True,
                      options={'gtol': 1e-7, 'ftol': 1e-10})
    assert result.success and np.isfinite(result.x).all()
    terms = {str(d):float(result.x[n+i]) for d,i in columns.items()} if use_donor else {}
    return dict(fields=field_names,mean=mean.tolist(),scale=scale.tolist(),geometry=result.x[:n].tolist(),
                donor_intercept=terms,discordant_queries=int(round(queries)),pairs=len(samples),loss=result.fun)


def score(model, donor, features):
    x = np.array([features[k] for k in model['fields']])
    scaled = (x-model['mean'])/model['scale']
    return float(scaled@np.asarray(model['geometry'])+model['donor_intercept'].get(str(donor),0.))


def checked(folder, split_name, total):
    groups, sources, assets = [], {}, {}
    for task in range(10):
        path = folder/f'task_{task}'/'verified.json'
        d = read(path)
        assert d['task']==task and d['split']==split_name and d['sampled'] is None
        assert d['protocol']==sha(PROTOCOL) and not d['plus_training_inputs']
        assert d['code']==sha(HERE/'collect.py')
        assert all(sha(Path(p))==h for p,h in {**d['provenance'],**d['assets']}.items())
        for g in d['rows']:
            rows = g['candidates']
            assert 3<=len(rows)<=4 and len({r['donor'] for r in rows})==len(rows)
            assert g==read(path.parent/f"episode_{g['episode']}.json")
            assert [r['rank'] for r in rows]==list(range(len(rows)))
            assert g['mean_donor'] in {r['donor'] for r in rows}
            groups.append(dict(task=task,**g))
        sources[str(path)] = sha(path)
        assets.update(d['assets'])
    assert len(groups)==len({g['episode'] for g in groups})==total
    return groups,sources,assets


def coverage(groups):
    return dict(starts=len(groups),extra_mean_candidates=sum(len(g['candidates'])==4 for g in groups),
                observed_transfers=sum(len(g['candidates']) for g in groups),
                new_physical_trials=sum(not r['reused'] for g in groups for r in g['candidates']),
                top3_hindsight_success=sum(max(r['success'] for r in g['candidates'][:3]) for g in groups),
                union_hindsight_success=sum(max(r['success'] for r in g['candidates']) for g in groups),
                mean_only_rescues=[g['episode'] for g in groups if len(g['candidates'])==4
                    and g['candidates'][3]['success'] and not any(r['success'] for r in g['candidates'][:3])])


def train(folder, output):
    groups,sources,_ = checked(folder,'train',308)
    train_ids = {g['episode'] for g in groups}
    assert all(r['donor'] in train_ids and r['donor']!=g['episode'] for g in groups for r in g['candidates'])
    model = dict(geometry=fit(groups,False),donor_prior=fit(groups,True),sources=sources,
                 protocol=sha(PROTOCOL),training_coverage=coverage(groups),train_ids=sorted(train_ids),plus_training_inputs=0)
    write(output,model)
    print(model['training_coverage'],flush=True)


def evaluate(folder, weights, out):
    model = read(weights)
    assert model['protocol']==sha(PROTOCOL) and not model['plus_training_inputs']
    assert all(sha(Path(p))==h for p,h in model['sources'].items())
    groups,sources,assets = checked(folder,'validation',70)
    assert set(model['train_ids']).isdisjoint(g['episode'] for g in groups)
    assert all(r['donor'] in model['train_ids'] for g in groups for r in g['candidates'])
    names = ('nearest','second','mean_proposal','geometry','donor_prior')
    counts = dict.fromkeys(names,0)
    pairs = {arm:{'wins':[],'losses':[]} for arm in names[:-1]}
    rows = []
    for group in groups:
        choices = group['candidates']
        selected = {'nearest':choices[0],'second':choices[1],
                    'mean_proposal':next(r for r in choices if r['donor']==group['mean_donor'])}
        for arm in names[-2:]:
            selected[arm] = max(choices,key=lambda r:score(model[arm],r['donor'],r['features']))
        for arm in names:
            r = selected[arm]
            counts[arm] += r['success']
            rows.append(dict(task=group['task'],arm=arm,**{k:r[k] for k in
                             ('episode','donor','success','steps','action_sha256','reused')}))
            if arm!='donor_prior' and r['success']!=selected['donor_prior']['success']:
                key = 'wins' if selected['donor_prior']['success'] else 'losses'
                pairs[arm][key].append(group['episode'])
    assert counts['nearest']==53 and counts['second']==56
    eligible = (counts['donor_prior']>=56 and counts['donor_prior']>max(counts['second'],counts['geometry'])
                and len(pairs['nearest']['losses'])<=2)
    out.mkdir()
    cases = out/'cases.csv'
    with cases.open('w',newline='') as f:
        csv_writer = csv.DictWriter(f,fieldnames=tuple(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    result = dict(scores=counts,pairs=pairs,eligible=eligible,coverage=coverage(groups),weights=sha(weights),
                  sources=sources,assets=assets,csv=sha(cases),plus_training_inputs=0)
    write(out/'verified.json',result)
    print(counts,eligible,result['coverage'],flush=True)


if __name__=='__main__':
    args = [Path(v).absolute() for v in sys.argv[2:]]
    {'fit':train,'evaluate':evaluate}[sys.argv[1]](*args)
