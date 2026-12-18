"""Verify uncertainty-aware choices and determine the clean development gate."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys


def report(out, base):
    paired = []
    for t in range(10):
        past = defaultdict(dict)
        for line in (base/f'task_{t}/trials.jsonl').read_text().splitlines():
            r = json.loads(line)
            past[r['episode']][r['arm']] = r
        data = defaultdict(dict)
        for line in (out/f'task_{t}/trials.jsonl').read_text().splitlines():
            r = json.loads(line)
            e, a = r['episode'], r['arm']
            assert a not in data[e] and r['initial']==past[e]['geometry']['initial']
            table = json.loads((out/f'task_{t}/episode_{e}_scores.json').read_text())
            assert r['source']==min(table,key=lambda v:v['scores'][a])['donor']
            data[e][a]=r
        assert past.keys()==data.keys()
        for e,p in past.items():
            a,b = [data[e][k] for k in ('start_risk','grasp_risk')]
            if a['source']==b['source']:
                assert a['commands']==b['commands'] and a['success']==b['success']
            row = dict(episode=e,task=t)
            for label,v in {**p,**data[e]}.items():
                row[label+'_source'] = v['source']
                row[label+'_success'] = v['success']
            row.update(start_risk_new=int(not a['reused']),grasp_risk_new=int(not b['reused']))
            paired.append(row)
    assert len(paired)==70
    summary = {}
    for a in ('geometry','start_penalty','grasp_penalty','start_risk','grasp_risk'):
        summary[a] = dict(
            success=sum(r[a+'_success'] for r in paired),
            donor_changes=sum(r[a+'_source']!=r['geometry_source'] for r in paired),
            wins=[r['episode'] for r in paired if r[a+'_success']>r['geometry_success']],
            losses=[r['episode'] for r in paired if r[a+'_success']<r['geometry_success']])
    g = summary['grasp_risk']['success']
    result = dict(scores=summary, clean_episodes=len(paired),
                  newly_simulated={a:sum(r[a+'_new'] for r in paired) for a in ('start_risk','grasp_risk')},
                  eligible_for_development=g>=summary['geometry']['success']+3 and g>summary['start_risk']['success'],
                  protocol=sha256((out.parent/'uncertainty_protocol.md').read_bytes()).hexdigest())
    with (out/'paired_cases.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]))
        w.writeheader()
        w.writerows(paired)
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
