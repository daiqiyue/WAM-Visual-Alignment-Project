"""Check the 24-step cutoff against confirmed grasp labels in recorded clean demonstrations."""
from pathlib import Path
import json
import numpy as np
from research_week_20261204.causal_approach.gate import OnlineGate,read,sha,save_csv

HERE=Path(__file__).resolve().parent
W=HERE.parent
source=W/'causal_approach'
verify=read(W.parent/'v318_original_grasp_events/verified.json')
events={}
for p,h in verify['sources'].items():
    assert sha(p)==h
    for r in read(p)['rows']:
        for m in r['labels']:
            if m['lead']==16:
                k=(r['episode'],m['contact_step'])
                v=(m['target'],max(m['contact_step']+2,m['motion_step']))
                assert k not in events or events[k]==v
                events[k]=v
params=read(source/'stage_7551412/parameters.json')
rows=[]
for task in range(10):
    p=source/'CPU_7551412'/f'task_{task}.json'
    assert sha(p)==read(p.with_name(f'receipt_{task}.json'))['sha256']
    for r in read(p):
        gate=OnlineGate(params[str(task)])
        for obs in r['observations']:
            gate.advance(np.asarray(obs))
            if gate.trigger is not None:break
        target,confirmation=events[r['episode'],r['contact']]
        end=None if gate.trigger is None else gate.trigger+24
        rows.append(dict(split=r['split'],task=task,episode=r['episode'],target=target,contact=r['contact'],
                   confirmed=confirmation,trigger=gate.trigger,end=end,confirmed_by_end=int(end is not None and confirmation<=end)))
assert len(rows)==len({r['episode'] for r in rows})==378
out=HERE/'results';save_csv(out/'clean_cutoff.csv',rows)
scope={}
for split in ('train','validation'):
    group=[r for r in rows if r['split']==split]
    scope[split]=dict(episodes=len(group),triggered=sum(r['trigger'] is not None for r in group),
         confirmed_by_end=sum(r['confirmed_by_end'] for r in group))
(out/'clean_cutoff.json').write_text(json.dumps(dict(population=scope,scope='clean demonstrations with verified original first-target labels; one validation episode has no eligible event',
    new_fits=0,code=sha(__file__),sources=[str(source/'CPU_7551412'),str(W.parent/'v318_original_grasp_events/verified.json')]),indent=2))
print(scope)
