"""Summarize actual or exactly reused paired direct-development results."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def report(plan_path):
    here=Path(__file__).resolve().parent
    plan=read(plan_path)
    assert plan['protocol']==sha(here/'direct_protocol.md')
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    out=here/'direct_results'
    out.mkdir(exist_ok=True)
    cases,assets,new=set(),{},set()
    table=[]
    for item in plan['cases']:
        case=item['case']
        cid=case['case_id']
        assert cid not in cases
        cases.add(cid)
        b=read(Path(item['base']))
        result=dict(case=cid,category=case['category'],task=case['task_index'],native=b['native'],base=b['success'])
        for arm,source in item['choices'].items():
            key=str(source)
            reused=key in item['known']
            if reused:
                file=Path(item['known'][key])
                prior=read(file)
                assert prior['source']==source
            else:
                file,=here.glob(f'direct_*/{cid}/donor_{source}/verified.json')
                prior=read(file)
                assert prior['plan']==sha(plan_path) and prior['case']==cid and prior['donor']==source
                new.add((cid,source))
                assets[str(file.parent/'actions.npy')]=prior['actions']
                assets[str(file.parent/'initial_sim_state.npy')]=prior['initial']
            meta=file.parent/'metadata.json'
            assert sha(meta)==prior['metadata']
            m=read(meta)
            assert m['status']=='completed' and m['steps']==prior['steps'] and int(m['success'])==prior['success']
            assert sha(file.parent/'actions.npy')==prior['actions']
            assert sha(file.parent/'initial_sim_state.npy')==prior['initial']==b['initial']
            result.update({arm:prior['success'],arm+'_donor':source,arm+'_reused':int(reused),
                           arm+'_steps':prior['steps'],arm+'_proof':str(file)})
        table.append(result)
    assert len(table)==40 and len(new)==sum(len(x['run']) for x in plan['cases'])
    assert len(assets)==2*len(new)
    rng=np.random.default_rng(7573566)
    draws=rng.integers(0,10,size=(20000,10))
    scores={}
    for category in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        rows=[v for v in table if (v['category']!='Clean' if category=='OOD' else v['category']==category)]
        scores[category]=dict(n=len(rows))
        for arm in ('native','base','source_only','relation'):
            scores[category][arm]=sum(v[arm] for v in rows)
        for arm in ('native','base','source_only'):
            changes=np.array([sum(v['relation']-v[arm] for v in rows if v['task']==i) for i in range(10)])
            ns=np.array([sum(v['task']==i for v in rows) for i in range(10)])
            scores[category]['relation_vs_'+arm]=dict(
                gains=[v['case'] for v in rows if v['relation']>v[arm]],
                losses=[v['case'] for v in rows if v['relation']<v[arm]],
                task_bootstrap_interval_pp=np.quantile(100*changes[draws].sum(1)/ns[draws].sum(1),[.025,.975]).tolist())
    p=out/'paired_cases.csv'
    with p.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    result=dict(cases=len(table),scores=scores,new_distinct_rollouts=len(new),assets=assets,
                paired_cases=sha(p),plan=sha(plan_path))
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='assets'},indent=2),flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]))
