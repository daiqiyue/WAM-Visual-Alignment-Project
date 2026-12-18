"""Separate physical placement progress from early success while still held."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys


def report(out):
    data={}
    assets={}
    for t in range(10):
        p=out/f'task_{t}/trials.jsonl'
        assets[str(p)]=sha256(p.read_bytes()).hexdigest()
        for line in p.read_text().splitlines():
            r=json.loads(line)
            q=data.setdefault(r['episode'],{})
            assert r['arm'] not in q
            q[r['arm']]=r
    n=len(data)
    assert n==70
    arms=('base','nominal','oracle3d')
    summary={}
    table=[]
    for e,trial in sorted(data.items()):
        ref=trial['base']
        row=dict(episode=e,task=ref['task'],donor=ref['donor'])
        for arm in arms:
            r=trial[arm]
            assert r['initial']==ref['initial'] and r['donor']==ref['donor']
            row[arm]=r['success']
            row[arm+'_early_held']=int(any(v.get('terminal_before_open',False) for v in r['events'].values()))
            row[arm+'_n_eligible']=len(r['events'])
            row[arm+'_reused']=int(r['reused'])
        table.append(row)
    paired_goals={(e,g) for e in data for g in set.intersection(*[set(data[e][a]['events']) for a in arms])}
    def error(v):
        return 100*sum(x*x for x in v['after'])**.5
    for arm in arms:
        xs=[x[arm] for x in data.values()]
        onset=[a for x in xs for a in x['events'].values()]
        common=[data[e][arm]['events'][k] for e,k in paired_goals]
        wins=[x['episode'] for x in table if x[arm]>x['base']]
        summary[arm]=dict(success=sum(x['success'] for x in xs),wins=wins,
            losses=[x['episode'] for x in table if x[arm]<x['base']],qualified=len(onset),
            contacts_lost_in_insert=sum(v['loss'] for v in onset),
            recorded_openings=sum(v['opened'] for v in onset), early_held=sum(x[arm+'_early_held'] for x in table),
            wins_while_still_held=[x['episode'] for x in table if x['episode'] in wins and x[arm+'_early_held']],
            common_mean_goal_error_cm=statistics.mean(map(error,common)) if common else None)
    assert summary['base']['success']==53
    d=summary['oracle3d']
    decision=(d['success']>=56 and d['success']>summary['nominal']['success'] and not d['wins_while_still_held'])
    p=out/'cases.csv'
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    proof=dict(episodes=n,summary=summary,eligible_for_vision_fit=decision,
               common_evaluated_goal_events=len(paired_goals),pair_file=sha256(p.read_bytes()).hexdigest(),
               assets=assets)
    (out/'verified.json').write_text(json.dumps(proof,indent=2)+'\n')
    print({k:v for k,v in proof.items() if k!='assets'},flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]))
