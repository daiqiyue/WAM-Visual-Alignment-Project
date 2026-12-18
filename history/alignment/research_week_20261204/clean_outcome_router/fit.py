"""Fit switching rules on original clean outcomes and freeze them before readback."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE/'protocol.md'
ARMS = ('task_only','action_only','visual_and_action')


def records():
    rows,sources,tasks = [],{},set()
    final_proofs=sorted(HERE.glob('paired_*/approved.json'))
    partial_proofs=sorted(HERE.glob('paired_*/accepted_completed_task.json'))
    for finished in final_proofs+partial_proofs:
        job = read(finished)
        assert not job['smoke'] and not job['plus_training_inputs'] and job['protocol']==sha(PROTOCOL)
        if finished in partial_proofs:
            assert not (finished.parent/'approved.json').exists() and len(job['tasks'])==1
            assert sha(Path(job['log']))==job['log_sha256'] and job['next_task_failed_before_scoring']
        for t in job['tasks']:
            path = finished.parent/f'task_{t}/verified.json'
            data = read(path)
            if finished in partial_proofs:
                assert sha(path)==job['verified_task_sha256']
            assert t not in tasks and data['task']==t and not data['smoke']
            assert not data['plus_training_inputs'] and data['protocol']==sha(PROTOCOL)
            assert data['code']==sha(HERE/'collect.py') and data['signals']==sha(HERE/'signals.py')
            if 'precision' in data:
                proof=data['precision']
                assert job['precision'] and data['renderer']==sha(HERE/'precision_renderer.py')
                assert proof['code']==sha(HERE/'recover_precision.py') and proof['protocol']==sha(HERE/'precision_protocol.md')
                assert set(proof['probes'])=={str(HERE/f'reset_probe_{j}/verified.json') for j in (7581589,7581717)}
                assert all(sha(Path(p))==h for p,h in proof['probes'].items())
                assert sha(Path(proof['snapshot']))==proof['snapshot_sha256']
                snapshot=read(Path(proof['snapshot']))
                assert snapshot['task']==t and snapshot['code']==sha(HERE/'headless_references.py')
                assert all(sha(Path(p))==h for p,h in snapshot['archives'].items())
                assert len(proof['audit'])==2*len(data['rows'])
                assert all(sha(Path(p))==h for p,h in proof['audit'].items())
                if 'isolated' in proof:
                    isolation=proof['isolated']
                    qualifier=HERE/'precision_isolation_7582200/verified.json'
                    assert t==9 and isolation['code']==sha(HERE/'recover_isolated.py')
                    assert isolation['qualifier']==sha(qualifier) and not read(qualifier)['fit_eligible']
                    assert len(isolation['exits'])==2*len(data['rows'])
                    assert all(sha(Path(p))==h and read(Path(p))['scored'] for p,h in isolation['exits'].items())
                for row in data['rows']:
                    assert snapshot['rows'][str(row['episode'])]['digests']==row['init']
                    audits=[read(path.parent/f"init_{row['episode']}_{arm}.json") for arm in ('native','retrieval')]
                    assert all(x['episode']==row['episode'] and x['common']==row['start'] for x in audits)
                    assert all(set(x['repair'])=={'actuator_control','qacc_warmstart'} and max(x['repair'].values())<1.e-10 for x in audits)
                    assert audits[0]['live']==row['start'] and audits[1]['live'][2]==row['start'][2]
            elif 'recovery' in data:
                proof=data['recovery']
                assert job['recovery'] and data['renderer']==sha(HERE/'recovery_renderer.py')
                assert proof['code']==sha(HERE/'recover.py') and proof['protocol']==sha(HERE/'recovery_protocol.md')
                assert proof['probe']==sha(HERE/'reset_probe_7581283/verified.json')
                assert len(proof['audit'])==2*len(data['rows'])
                assert all(sha(Path(p))==h for p,h in proof['audit'].items())
                for row in data['rows']:
                    audits=[read(path.parent/f"init_{row['episode']}_{arm}.json") for arm in ('native','retrieval')]
                    assert all(x['episode']==row['episode'] and x['common']==row['start'] and x['qacc_repaired_max_delta']<1.e-10 for x in audits)
                    assert audits[0]['live']==row['start'] and audits[1]['live'][2]==row['start'][2]
                    assert bool(audits[0]['qacc_repaired_max_delta'])==bool(audits[1]['qacc_repaired_max_delta'])
            else:
                assert not job.get('recovery') and data['renderer']==sha(HERE/'renderer.py')
            assert all(sha(Path(p))==h for p,h in data['sources'].items())
            for r in data['rows']:
                verify = read(path.parent/f"episode_{r['episode']}.json")
                assert r==verify and r['task']==t and len(r['init'])==7 and r['donor']!=r['episode']
                assert set(r['outcomes'])=={'native','retrieval'}
            tasks.add(t)
            rows.extend(data['rows'])
            sources[str(path)] = sha(path)
        sources[str(finished)] = sha(finished)
    assert tasks==set(range(10)) and len(rows)==len({r['episode'] for r in rows})==378
    assert Counter(r['split'] for r in rows)=={'train':308,'validation':70}
    return rows,sources


def features(row, arm):
    vals = {f'task_{i}':float(row['task']==i) for i in range(10)}
    if arm!='task_only':
        vals.update(row['action'])
    if arm=='visual_and_action':
        vals.update(row['visual'])
    return vals


def delta(row):
    y = row['outcomes']
    return y['retrieval']['success']-y['native']['success']


def fit(rows, arm):
    assert rows and all(r['split']=='train' for r in rows)
    keys = tuple(features(rows[0],arm))
    a = np.asarray([list(features(i,arm).values()) for i in rows])
    center,scale = a.mean(axis=0),np.maximum(a.std(axis=0),1.e-8)
    x = np.c_[np.ones(len(a)),(a-center)/scale]
    weights = np.linalg.solve(x.T@x+np.diag([0.]+[.1*len(a)]*len(keys)),x.T@np.asarray([delta(r) for r in rows]))
    assert np.isfinite(weights).all()
    return dict(fields=keys,center=center.tolist(),scale=scale.tolist(),weights=weights.tolist())


def score(model, row, arm):
    vals = features(row,arm)
    a = np.asarray([vals[k] for k in model['fields']])
    return float(np.r_[1.,(a-model['center'])/model['scale']]@model['weights'])


def calibration(rows, arm):
    tasks = defaultdict(list)
    for row in sorted(rows,key=lambda x:(x['task'],x['episode'])):
        tasks[row['task']].append(row)
    prediction = []
    for fold in range(5):
        train = [r for group in tasks.values() for i,r in enumerate(group) if i%5!=fold]
        held = [r for group in tasks.values() for i,r in enumerate(group) if i%5==fold]
        assert {r['episode'] for r in train}.isdisjoint(r['episode'] for r in held)
        model = fit(train,arm)
        prediction.extend((score(model,r,arm),delta(r)) for r in held)
    thresholds = sorted({0.,*(s for s,_ in prediction if s>0)})
    choices = []
    for cutoff in thresholds:
        selected = [d for s,d in prediction if s>cutoff]
        losses = sum(d==-1 for d in selected)
        if losses/len(prediction)<=.05:
            choices.append((sum(selected),-losses,cutoff,len(selected)))
    gain,neg_losses,cutoff,switches = max(choices)
    return dict(threshold=cutoff,enabled=bool(gain>0),training_net_gain=gain,training_losses=-neg_losses,
                training_switches=switches,folds=5)


def train(out):
    rows,sources = records()
    training = [r for r in rows if r['split']=='train']
    models = {arm:dict(readout=fit(training,arm),route=calibration(training,arm)) for arm in ARMS}
    data = dict(models=models,protocol=sha(PROTOCOL),sources=sources,train_ids=sorted(r['episode'] for r in training),plus_training_inputs=0)
    write(out,data)
    print({arm:m['route'] for arm,m in models.items()},flush=True)


def validate(weights,out):
    rows,sources = records()
    state = read(weights)
    assert state['sources']==sources and state['protocol']==sha(PROTOCOL) and not state['plus_training_inputs']
    fit_ids = set(state['train_ids'])
    validation = [r for r in rows if r['split']=='validation']
    assert fit_ids=={r['episode'] for r in rows if r['split']=='train'} and fit_ids.isdisjoint(r['episode'] for r in validation)
    native = sum(r['outcomes']['native']['success'] for r in validation)
    retrieval = sum(r['outcomes']['retrieval']['success'] for r in validation)
    scores,table = {},[]
    for arm,config in state['models'].items():
        wins,losses,switched = [],[],0
        for r in validation:
            p = score(config['readout'],r,arm)
            switch = bool(config['route']['enabled'] and p>config['route']['threshold'])
            switched += switch
            if switch and delta(r)>0:
                wins.append(r['episode'])
            if switch and delta(r)<0:
                losses.append(r['episode'])
            table.append(dict(episode=r['episode'],task=r['task'],model=arm,switch=switch,score=p,
                              native=r['outcomes']['native']['success'],retrieval=r['outcomes']['retrieval']['success']))
        scores[arm] = dict(successes=native+len(wins)-len(losses),choices_visual=switched,wins=wins,losses=losses)
    main = scores['visual_and_action']
    eligible = main['successes']>=native-3 and len(main['losses'])<=3 and len(main['wins'])>=1 and main['choices_visual']>=10
    out.mkdir()
    csv_file = out/'cases.csv'
    with csv_file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    data = dict(native=native,retrieval=retrieval,hindsight=sum(any(u['success'] for u in r['outcomes'].values()) for r in validation),
                scores=scores,eligible=eligible,starts=70,weights=sha(weights),csv=sha(csv_file),plus_training_inputs=0)
    write(out/'verified.json',data)
    print(data,flush=True)


if __name__=='__main__':
    paths = [Path(p).absolute() for p in sys.argv[2:]]
    {'train':train,'validate':validate}[sys.argv[1]](*paths)
