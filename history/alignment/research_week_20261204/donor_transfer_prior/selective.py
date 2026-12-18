"""Calibrate a conservative score-margin switch using original clean transfers only."""

import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path
import sys

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from .rank import HERE, checked, fit, score

PROTOCOL = HERE/'selective_protocol.md'


def decision(model, choices):
    scores = [score(model,r['donor'],r['features']) for r in choices]
    best = max(range(len(scores)),key=scores.__getitem__)
    return choices[best],scores[best]-scores[0]


def upper_loss(n, losses):
    z = 1.2815515655446004
    p = losses/n
    return (p+z*z/(2*n)+z*sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def metrics(rows, threshold):
    switches = [r for r in rows if r['margin']>threshold]
    gains = sum(r['outcome']>0 for r in switches)
    losses = sum(r['outcome']<0 for r in switches)
    return dict(threshold=threshold,switches=len(switches),gains=gains,losses=losses,net=gains-losses,
                upper=upper_loss(len(rows),losses))


def calibrate(train_dir, weights, dest):
    state = read(weights)
    groups,sources,_ = checked(train_dir,'train',308)
    assert state['sources']==sources and not state['plus_training_inputs']
    assert sorted(g['episode'] for g in groups)==state['train_ids']
    split = defaultdict(list)
    for group in sorted(groups,key=lambda g:(g['task'],g['episode'])):
        split[group['task']].append(group)
    folds = [[g for gs in split.values() for i,g in enumerate(gs) if i%5==fold] for fold in range(5)]
    outcomes = []
    for fold,held in enumerate(folds):
        train = [g for i,groups in enumerate(folds) for g in groups if i!=fold]
        assert {g['episode'] for g in train}.isdisjoint(g['episode'] for g in held)
        model = fit(train,True)
        for group in held:
            nearest = group['candidates'][0]
            chosen,margin=decision(model,group['candidates'])
            outcomes.append(dict(episode=group['episode'],task=group['task'],fold=fold,margin=margin,
                                 outcome=chosen['success']-nearest['success'],base=nearest['success']))
    assert len(outcomes)==len({r['episode'] for r in outcomes})==308
    thresholds = sorted({0.,*(r['margin'] for r in outcomes)})
    grid = [metrics(outcomes,t) for t in thresholds]
    best = max((v for v in grid if v['upper']<=2/70),key=lambda v:(v['net'],-v['losses'],v['threshold']))
    write(dest,dict(selected=best,unrestricted=grid[0],grid=grid,outcomes=outcomes,sources=sources,
                    protocol=sha(PROTOCOL),weights=sha(weights),clean_training_starts=len(groups),plus_training_inputs=0))
    print('Calibration',best,flush=True)


def evaluate(val_dir, weights, calibration, old_comparison, dest):
    state,cap,full = read(weights),read(calibration),read(old_comparison)
    assert cap['weights']==full['weights']==sha(weights) and cap['sources']==state['sources']
    assert cap['protocol']==sha(PROTOCOL) and not any(x['plus_training_inputs'] for x in (state,cap,full))
    groups,sources,assets = checked(val_dir,'validation',70)
    assert sources==full['sources'] and set(state['train_ids']).isdisjoint(g['episode'] for g in groups)
    rows,wins,losses = [],[],[]
    cutoff = cap['selected']['threshold']
    for group in groups:
        nearest = group['candidates'][0]
        chosen,margin = decision(state['donor_prior'],group['candidates'])
        r = chosen if margin>cutoff else nearest
        rows.append(dict(episode=group['episode'],task=group['task'],donor=r['donor'],native_donor=nearest['donor'],
                         score_margin=margin,switched=r['donor']!=nearest['donor'],success=r['success'],
                         native_success=nearest['success'],action_sha256=r['action_sha256']))
        if r['success']>nearest['success']:
            wins.append(group['episode'])
        elif r['success']<nearest['success']:
            losses.append(group['episode'])
    successes = sum(r['success'] for r in rows)
    assert sum(r['native_success'] for r in rows)==full['scores']['nearest']==53
    eligible = successes>=56 and successes>max(full['scores']['second'],full['scores']['geometry']) and len(losses)<=2
    dest.mkdir()
    table=dest/'cases.csv'
    with table.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outcome=dict(mode='selective',scores=full['scores']|{'selective':successes},wins=wins,losses=losses,eligible=eligible,
                 coverage=full['coverage'],weights=sha(weights),calibration=sha(calibration),sources=sources,assets=assets,
                 csv=sha(table),plus_training_inputs=0,switched=sum(r['switched'] for r in rows))
    write(dest/'verified.json',outcome)
    print('Held-out result',successes,len(wins),len(losses),eligible,flush=True)


if __name__=='__main__':
    args = [Path(x).absolute() for x in sys.argv[2:]]
    {'calibrate':calibrate,'evaluate':evaluate}[sys.argv[1]](*args)
