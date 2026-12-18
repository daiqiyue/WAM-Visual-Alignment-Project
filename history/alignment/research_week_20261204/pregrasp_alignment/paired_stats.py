"""Describe task-cluster variation for the fixed paired clean replays."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


def interval(frame, a, b):
    tasks=sorted({r['task'] for r in frame})
    pairs=[[r for r in frame if r['task']==t] for t in tasks]
    per_task=np.array([np.mean([int(r[a])-int(r[b]) for r in items]) for items in pairs])
    draw=np.random.default_rng(9725).choice(len(tasks),(20000,len(tasks)),replace=True)
    estimate=np.quantile(per_task[draw].mean(1),[.025,.975])
    out=dict(mean_equal_task_pp=float(100*per_task.mean()),descriptive_ten_task_bootstrap_95pp=(100*estimate).tolist(),
             per_task_pp={t:float(100*x) for t,x in zip(tasks,per_task,strict=True)},
             gains=[int(r['episode']) for r in frame if r[a]>r[b]],
             losses=[int(r['episode']) for r in frame if r[a]<r[b]])
    return out


def run(endpoint, mix, dest):
    a={}
    for file in sorted(endpoint.glob('task_*/verified.json')):
        for row in json.loads(file.read_text())['rows']:
            e=row['episode']
            p=a.setdefault(e,dict(episode=e,task=row['task']))
            p[row['arm']+'_success']=row['success']
            p[row['arm']+'_acquired']=row['acquired']
    with (mix/'cases.csv').open(newline='') as f:
        other=list(csv.DictReader(f))
    for r in other:
        for key in ('episode','task','base','same','mix'):
            value=r[key]
            r[key]=int(value=='True') if value in ('True','False') else int(value)
    assert len(a)==len(other)==70
    endpoints={f'{arm}_{key}':interval(list(a.values()),f'{arm}_{key}',f'base_{key}')
               for arm in ('wrist','visual','oracle') for key in ('success','acquired')}
    stages={f'{arm}_vs_{base}':interval(other,arm,base)
            for arm,base in (('same','base'),('mix','base'),('mix','same'))}
    (dest/'paired_statistics.json').write_text(json.dumps(dict(endpoint=endpoints,phase_mix=stages),indent=2)+'\n')


if __name__=='__main__':
    run(*(Path(p) for p in sys.argv[1:]))
