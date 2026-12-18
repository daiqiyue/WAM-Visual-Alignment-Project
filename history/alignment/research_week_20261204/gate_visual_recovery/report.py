"""Independently score all temporal interventions, including the observation-only baselines."""
import csv
import json
from pathlib import Path

import numpy as np

from research_week_20261204.causal_approach.gate import read, sha
from v415_visual_recovery_bound.probe import array_hash

HERE=Path(__file__).resolve().parent
ARMS=('native','during','after','continuous')


def save(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report():
    p=read(HERE/'lock.json')
    assert all(sha(k)==v for k,v in p['sources'].items())
    proof=sha(HERE/'lock.json')
    jobs=list(HERE.glob('GPU_*/completed.json'))
    by_key={}
    for job in jobs:
        r=read(job)
        assert r['lock']==proof
        for case,arm,hsh in r['rows']:
            assert (case,arm) not in by_key
            stamps=list(HERE.glob(f'GPU_*/{case}_{arm}_verified.json'))
            assert len(stamps)==1
            row=read(stamps[0])
            assert row['actions_sha256']==hsh==sha(row['actions']) and row['lock']==proof
            by_key[case,arm]=row
    assert set(by_key)=={(c,a) for c in p['cases'] for a in ARMS[1:]}
    raw=[];assets={}
    for case,c in p['cases'].items():
        native=np.load(c['actions'])
        assert len(native)==c['steps'] and sha(c['actions'])==c['actions_sha256']
        ref=read(c['case']['canonical_start_reference'])
        assert sha(c['case']['canonical_start_reference'])==c['case']['canonical_reference_sha256']
        line=dict(case=case,task=c['case']['task_index'],native=c['native_success'])
        starts=[]
        for a in ARMS[1:]:
            r=by_key[case,a]
            acts=np.load(r['actions'])
            assert r['initial']==ref and r['native']==line['native'] and r['task']==line['task']
            assert acts.shape==(r['steps'],7) and np.isfinite(acts).all() and np.all(np.isin(acts[:,6],[-1,1]))
            assert r['success'] or r['done'] or len(acts)==520
            tr=r['trigger'];changes=r['exact_prefix']
            starts.append((tr,r['trigger_physics']))
            np.testing.assert_array_equal(acts[:changes],native[:changes])
            if changes<len(acts):
                assert tr is not None and np.any(acts[changes]!=native[changes])
                assert changes >= tr+(24 if a=='after' else 0)
            else:
                assert r['success']==line['native'] and len(acts)==len(native)
            assert len(r['history'])==(len(acts)+7)//8
            for j,h in enumerate(r['history']):
                step=8*j
                want=False if tr is None or step<tr else ((a in ('during','continuous') and step<tr+24) or (a in ('after','continuous') and step>=tr+24))
                assert h['step']==step and h['seed']==7+j and h['clean']==want
                if step+8<=len(acts):
                    assert array_hash(acts[step:step+8])==h['command']
            assert sum(h['clean'] for h in r['history'])==r['switched_chunks']
            line[a]=r['success']
            line[a+'_steps']=r['steps']
            line[a+'_prefix']=changes
            line[a+'_clean_blocks']=r['switched_chunks']
            assets[r['actions']]=r['actions_sha256']
        assert len(set(starts))==1
        tr=starts[0][0]
        # The two branches using the same clean observations through the first 24 steps
        # must actually issue identical commands, observations and branch-state hashes.
        short,long=[by_key[case,a] for a in ('during','continuous')]
        end=min(short['steps'],long['steps'],tr+24 if tr is not None else 520)
        np.testing.assert_array_equal(np.load(short['actions'])[:end],np.load(long['actions'])[:end])
        assert short['history'][:(end+7)//8]==long['history'][:(end+7)//8]
        if end == min(short['steps'],long['steps']):
            assert short['steps']==long['steps'] and short['success']==long['success']
        line['trigger']=tr
        raw.append(line)
    out=HERE/'results'
    out.mkdir(exist_ok=True)
    save(out/'cases.csv',raw)
    score={a:np.array([r[a] for r in raw]) for a in ARMS}
    contrasts=[]
    for new,ref in [('during','native'),('after','native'),('continuous','native'),('continuous','during'),('continuous','after'),('after','during')]:
        diff=score[new]-score[ref]
        ids=lambda sign:' '.join(r['case'] for r,delta in zip(raw,diff) if delta==sign)
        contrasts.append(dict(condition=new,reference=ref,net=int(diff.sum()),wins=ids(1),losses=ids(-1)))
    save(out/'paired.csv',contrasts)
    t=np.array([r['task'] for r in raw])
    assert sorted(np.bincount(t).tolist())==[4]*10
    measures=dict(early=.5*((score['during']-score['native'])+(score['continuous']-score['after'])),
                  late=.5*((score['after']-score['native'])+(score['continuous']-score['during'])),
                  interaction=score['continuous']-score['after']-score['during']+score['native'])
    np.testing.assert_array_equal(measures['early']+measures['late'],score['continuous']-score['native'])
    parts=[]
    for m,v in measures.items():
        by_task=np.array([v[t==i].mean() for i in range(10)])
        limits=np.quantile(np.random.default_rng(135).choice(by_task,(20000,10)).mean(1),[.025,.975])
        parts.append(dict(effect=m,pp=100*v.mean(),low=100*limits[0],high=100*limits[1]))
    save(out/'effects.csv',parts)
    (out/'completed.json').write_text(json.dumps(dict(complete=True,diagnostic_only=True,new_direct_scores=0,
          lock=proof,cases=40,new_privileged_continuations=120,reused_native=40,
          jobs=[x.parent.name for x in jobs],counts={k:int(v.sum()) for k,v in score.items()},
          assets=assets,files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))


if __name__=='__main__':
    report()
