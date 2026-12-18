"""Clean donor carry windows and an online wrist tracking criterion."""
from pathlib import Path

import numpy as np

from research_week_20261204.grasp_handoff.model import read, sha
from research_week_20261204.grasp_aware_retrieval.selection import SOURCE

HERE = Path(__file__).resolve().parent
ARMS = ('base','timed_hold','lag_hold')


def phases(task, library):
    proof = read(SOURCE/'verified.json')
    path, = SOURCE.glob(f'CPU_*_t{task}/completed.json')
    assert sha(path)==proof['sources'][str(path)]
    bank = {r['e']:r for r in library}
    windows = {}
    for r in read(path)['rows']:
        e = r['episode']
        if e not in bank:
            continue
        assert r['split']=='train' and e not in windows
        c = {}
        for a in r['labels']:
            n = a['target']
            step = a['contact_step']
            c[n] = min(c.get(n,step),step)
        closed = bank[e]['cmd'][:,6]>0
        open4 = np.flatnonzero(np.convolve((~closed).astype(int),np.ones(4,int),'valid')==4)
        fields = []
        for name,start in sorted(c.items(),key=lambda x:x[1]):
            candidates = open4[open4>start]
            if not len(candidates):
                continue
            end = int(candidates[0])
            if end-start>=16 and closed[start:end].all():
                fields.append(dict(target=name,contact=int(start),release=end))
        windows[e] = [a for a in fields if not any(
            a is not b and a['contact'] < b['release'] and b['contact'] < a['release'] for b in fields)]
    assert windows.keys()==bank.keys()
    return windows


def at_step(windows,k):
    return next((w for w in windows if w['contact']+8<=k<=w['release']-8),None)


def projected_lag(reference, hand, k):
    move = reference[k]-reference[k-8]
    nominal = float(np.linalg.norm(move))
    limit = max(.01,nominal*.5)
    lag = float((reference[k]-hand[:3])@move / nominal) if nominal>=.003 else 0.
    return lag, limit
