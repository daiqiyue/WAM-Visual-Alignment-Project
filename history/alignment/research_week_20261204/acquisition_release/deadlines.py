import json
import math
import sys
from pathlib import Path

import numpy as np

from .detector import HERE,W,rows,dump_rows,sha

def read(f):return json.loads(Path(f).read_bytes())

def fit():
    rr=[r for r in rows(HERE/'clean_episodes.csv') if r['method']=='observed']
    groups={}
    for t in range(10):
        # The deadlines are fit to actual clean events; the detector may abstain.
        part=[r for r in rr if r['group']=='train' and int(r['task'])==t and r['onset']]
        groups[t]=float(np.median([int(r['truth'])-int(r['onset']) for r in part]))
    residuals=sorted(int(r['truth'])-int(r['onset'])-groups[int(r['task'])] for r in rr if r['group']=='cal' and r['onset'])
    assert len(residuals)==80
    q=residuals[math.ceil(.95*(len(residuals)+1))-1]
    delays={t:max(0,8*math.ceil((v+q)/8)) for t,v in groups.items()}
    source=W/'causal_approach/CPU_7551412'
    lengths={r['episode']:int(r['steps']) for t in range(10) for r in read(source/f'task_{t}.json')}
    audit=[]
    for r in rr:
        if r['group']!='validation':continue
        alarm=when(r['onset'],r['first'],delays[int(r['task'])],lengths[int(r['episode'])])
        audit.append(dict(episode=r['episode'],task=r['task'],truth=r['truth'],declared=r['first'],warning=alarm))
    dump_rows(HERE/'deadline_clean.csv',audit)
    proof=dict(medians=groups,residual=q,delays=delays,validation_alerts=sum(r['warning'] is not None for r in audit),validation_n=len(audit),
               source=sha(HERE/'clean_episodes.csv'),detector=sha(HERE/'detector.json'),protocol=sha(HERE/'deadline_protocol.md'))
    (HERE/'deadlines.json').write_text(json.dumps(proof,indent=2))
    print(proof)

def when(onset,declared,delay,steps):
    if onset is None or onset=='':return None
    time=int(onset)+delay
    return time if time<steps and (declared in (None,'') or int(declared)>time) else None

def check(path,kind):
    p=read(HERE/'deadlines.json');assert p['source']==sha(HERE/'clean_episodes.csv') and p['detector']==sha(HERE/'detector.json')
    inputs=rows(path)
    if kind=='background':
        inputs=[r for r in inputs if r['method']=='observed']
        bank=read(W/'gate_visual_recovery/lock.json')['cases']
        tasks={k:v['gate_task'] for k,v in bank.items()}
    else:
        bank={r['case_id']:r for r in read(W.parent/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
        names=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
        tasks={cid:names[read(Path(bank[cid]['metadata']).parent/'first_input.json')['instruction']] for cid in {r['case'] for r in inputs}}
    result=[]
    for r in inputs:
        task=tasks[r['case']];d=int(p['delays'][str(task)]);steps=int(r['steps'])
        alarm=when(r['onset'],r.get('first',r.get('declared')),d,steps)
        truth=r.get('truth',r.get('confirmed'))
        result.append(dict(case=r['case'],arm=r.get('arm','native'),category=r.get('category','Background Textures'),task=task,
                      steps=steps,success=int(r['success']),truth=truth,deadline_from_onset=d,warning=alarm,
                      remaining=None if alarm is None else steps-alarm,never_acquired=int(not truth)))
    dest=path.parent;dump_rows(dest/'deadline_cases.csv',result)
    counts={}
    for a in sorted(set(r['arm'] for r in result)):
        counts[a]={}
        for group in ['all','Clean','OOD']:
            g=[r for r in result if r['arm']==a and (group=='all' or (r['category']=='Clean')==(group=='Clean'))]
            if not g:continue
            flagged=[r for r in g if r['warning'] is not None]
            counts[a][group]=dict(n=len(g),warned=len(flagged),warned_fail=sum(1-r['success'] for r in flagged),total_fail=sum(1-r['success'] for r in g),
                warned_success=sum(r['success'] for r in flagged),total_success=sum(r['success'] for r in g),warned_never_acquired=sum(r['never_acquired'] for r in flagged),
                never_acquired=sum(r['never_acquired'] for r in g),median_steps_remaining=float(np.median([r['remaining'] for r in flagged])) if flagged else None)
    (dest/'deadline_result.json').write_text(json.dumps(dict(metrics=counts,source=sha(path),deadline=sha(HERE/'deadlines.json')),indent=2))
    print(counts)
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:check(Path(sys.argv[2]),sys.argv[1])
