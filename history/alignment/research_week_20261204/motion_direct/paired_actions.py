"""Compare actual issued commands while each arm still starts from identical physics."""
import csv
import json
from pathlib import Path
import numpy as np
from research_week_20261204.next_hand_supervision.run import read,save_csv,digest

HERE=Path(__file__).resolve().parent
def measure():
    out=HERE/'result';receipt=read(out/'completed.json')
    assert digest(out/'cases.csv')==receipt['sources']['cases.csv']
    source=read(HERE.parents[1]/'v184_query_free_wrist_policy/development/summary.json')['rows']
    parents={r['case_id']:Path(r['metadata']).parent for r in source if r['arm']=='query_free_wrist_alignment'}
    grouped={}
    with (out/'cases.csv').open() as f:
        for r in csv.DictReader(f):grouped.setdefault(r['case'],{})[r['arm']]=r
    stats=[]
    for case,arms in grouped.items():
        steps={r['trigger'] for r in arms.values()};assert len(steps)==1
        if '' in steps:continue
        t=int(steps.pop());loc=parents[case]
        native=np.load(loc/'actions.npy');assert len(native)>=t+4
        arrays={'native':native};success={'native':int(arms['dino']['native'])}
        for name,r in arms.items():
            a=np.load(Path(r['metadata']).parent/'actions.npy')
            np.testing.assert_array_equal(a[:t],native[:t]);arrays[name]=a;success[name]=int(r['success'])
        n=min(4,*[len(a)-t for a in arrays.values()]);assert n>0
        for ref in ('native','state_only','dino_shuffled'):
            d=arrays['dino'][t:t+n]-arrays[ref][t:t+n]
            assert not np.any(d[:,3:])
            stats.append(dict(case=case,category=arms['dino']['category'],task=arms['dino']['task'],step=t,reference=ref,
                              compared_steps=n,command_abs_change=float(np.abs(d[:,:3]).mean()),
                              max_abs_change=float(np.abs(d[:,:3]).max()),dino_success=success['dino'],ref_success=success[ref]))
    save_csv(out/'executed_command_pairs.csv',stats)
    summary={}
    for cat in ('Clean','OOD'):
        for ref in ('native','state_only','dino_shuffled'):
            rr=[r for r in stats if (r['category']=='Clean')==(cat=='Clean') and r['reference']==ref]
            d=np.array([r['command_abs_change'] for r in rr]);summary[cat+'_'+ref]=dict(n=len(rr),mean=float(d.mean()),
                median=float(np.median(d)),nonzero=int(sum(d>0)),gains=sum(r['dino_success']>r['ref_success'] for r in rr),
                losses=sum(r['dino_success']<r['ref_success'] for r in rr))
    (out/'executed_command_summary.json').write_text(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':print(measure())
