"""Validate matched starts, mode-dependent prefix, and terminal outcomes before counting."""
import itertools
import json
from pathlib import Path

import numpy as np

from .detector import HERE,W,rows,dump_rows,sha

ARMS=('fixed24','observed','until_end')
CATEGORIES=('Clean','Light Conditions','Background Textures','Sensor Noise')


def read(f):
    return json.loads(Path(f).read_bytes())


def paired(a,b):
    return dict(wins=sum(x>y for x,y in zip(a,b)),losses=sum(x<y for x,y in zip(a,b)),tied=sum(x==y for x,y in zip(a,b)))


def main():
    locked=read(HERE/'direct_lock.json')
    assert all(sha(k)==v for k,v in locked['sources'].items())
    cases=read(W/'motion_direct/lock.json')['cases']
    refs={r['case_id']:r for r in read(W.parent/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    manifests=list(HERE.glob('direct_*/completed.json'))
    assert len(manifests)==4
    observed={}
    assets={str(HERE/'detector.json'):sha(HERE/'detector.json')}
    for mf in manifests:
        m=read(mf);assert m['lock']==sha(HERE/'direct_lock.json')
        for r in m['rows']:
            key=r['case'],r['arm']
            assert key not in observed
            loc=mf.parent/r['arm']/r['case']
            assert read(loc/'verified.json')==r
            for name,field in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata'),('decisions.json','decisions')]:
                f=loc/name;assert sha(f)==r[field]
                if name.endswith('.npy'):assets[str(f)]=r[field]
            end=read(loc/'metadata.json')
            assert end['status']=='completed' and end['steps']==r['steps'] and bool(end['success'])==bool(r['success']) and end['reset_and_all_chunk_seeds_verified']
            reset=read(loc/'reset.json')
            assert reset['counter']==reset['reference_cache_entries_after']==0 and reset['RNG_seed']==7
            observed[key]=(r,loc,read(loc/'decisions.json'),np.load(loc/'actions.npy'))
    assert len(observed)==120
    records=[];prefixes=[]
    for c in cases:
        cid=c['case_id'];ref=refs[cid]
        record=dict(case=cid,task=c['task_index'],category=c['category'],native=int(ref['success']))
        for a in ARMS:
            r,loc,ev,act=observed[cid,a]
            assert r['category']==c['category'] and r['reference']==ref['metadata_sha256']
            assert len(act)==r['steps'] and len(ev)==(len(act)+7)//8
            assert r['native']==record['native']
            record[a]=r['success'];record[a+'_donor_steps']=r['donor_steps']
        for a,b in itertools.combinations(ARMS,2):
            ra,_,ea,aa=observed[cid,a];rb,_,eb,ab=observed[cid,b]
            assert ra['initial']==rb['initial']
            different=next((i for i,(x,y) in enumerate(zip(ea,eb)) if x['mode']!=y['mode']),None)
            k=min(len(aa),len(ab)) if different is None else 8*different
            np.testing.assert_array_equal(aa[:k],ab[:k])
            if different is None:
                assert len(aa)==len(ab) and ra['success']==rb['success']
            for i,(x,y) in enumerate(zip(ea,eb)):
                if different is not None and i>different:break
                assert (x['score'],x['onset'],x['declared'])==(y['score'],y['onset'],y['declared'])
            prefixes.append(dict(case=cid,first=a,second=b,identical_until=k,first_mode_difference=None if different is None else 8*different,
                                 entire_commands_identical=int(np.array_equal(aa,ab))))
        records.append(record)
    results=HERE/'results';results.mkdir(exist_ok=True)
    dump_rows(results/'cases.csv',records);dump_rows(results/'prefixes.csv',prefixes)
    overall={};transitions={}
    for category in (*CATEGORIES,'OOD'):
        group=[r for r in records if (r['category']!='Clean' if category=='OOD' else r['category']==category)]
        overall[category]=dict(n=len(group),**{a:sum(r[a] for r in group) for a in ('native',*ARMS)})
        transitions[category]={a:paired([r['observed'] for r in group],[r[a] for r in group]) for a in ('native','fixed24','until_end')}
    receipt=dict(jobs=[read(f)['job'] for f in manifests],cases=sha(results/'cases.csv'),prefixes=sha(results/'prefixes.csv'),
                 assets=assets,totals=overall,transitions=transitions)
    (results/'verified.json').write_text(json.dumps(receipt,indent=2))
    metric=read(HERE/'clean_verified.json')['metrics']['validation']
    physics=read(next(HERE.glob('CPU_*/verified.json')))['metrics']
    lines=['# Acquisition timing and direct control','', 'A clean-only detector recognizes first bilateral target contact followed by motion. The anchor is v184, the donor is v119. Both use the native 784-token interface. The 40 cases share physical starts and random seed rules and come from exposed development data.','',
           '| Development category | Native | 24 steps | Learned release | Until trial end |','|---|---:|---:|---:|---:|']
    for cat,m in overall.items():
        lines.append('| '+' | '.join([cat]+[f"{m[a]}/{m['n']}" for a in ('native',*ARMS)])+' |')
    lines+=['','## What the detector measured','',
      f"On 70 clean validation demonstrations with a verified acquisition, the learned detector issued {metric['observed']['timely']} on-time and {metric['observed']['early']} premature declarations. Fixed-24 issued {metric['fixed24']['timely']} on-time and {metric['fixed24']['early']} premature declarations. The validation scope excludes one episode without an eligible event.",
      '', 'On the 40 archived native background trials, the following table distinguishes early declarations on later-acquired targets from declarations when the target was never acquired. Empty declarations can overlap either group.',
      '', '| Release rule | On time | Early | Late | No call | Called on never-acquired | Empty false calls |','|---|---:|---:|---:|---:|---:|---:|']
    for a,m in physics.items():
        lines.append('| '+ ' | '.join([a]+[str(m[k]) for k in ('timely','early','late','abstain')]+[f"{m['without_event']}/{m['never_target']}",str(m['empty_false_declarations'])])+' |')
    lines+=['','## Direct paired OOD outcomes','']
    for a,s in transitions['OOD'].items():
        lines.append(f"- Learned release versus {a}: {s['wins']} gained, {s['losses']} lost, {s['tied']} tied.")
    lines+=['','The physical replay measures the native trajectories. Switching the policy changes subsequent observations. No hidden-state target labels or paired clean rendering enter the deployed policy. A learned detector in this setup recognizes motion compatible with acquisition and has no direct visual evidence of object identity.',
            '', '[Per-case outcomes](cases.csv) · [Bitwise common-prefix checks](prefixes.csv) · [Frozen scope](../protocol.md)']
    (results/'findings.md').write_text('\n'.join(lines)+'\n')
    print(overall,transitions['OOD'])

if __name__=='__main__':main()
