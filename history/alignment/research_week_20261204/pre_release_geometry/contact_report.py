from pathlib import Path
import csv,json,sys
import numpy as np
def run(out):
    rows=[json.loads(s) for t in range(10) for s in (out/f'task_{t}/audit.jsonl').read_text().splitlines()]
    assert len(rows)==len({r['episode'] for r in rows})==70
    records=[]
    for r in rows:
        for k,ev in r['release'].items():
            pre=[c==3 for d,c in r['contacts'][k] if d<0];a=np.asarray(r['offsets'][k])
            assert len(pre)==24 and a.shape==(3,3)
            records.append(dict(episode=r['episode'],release=int(k),source=r['source'],whole=r['success'],goal=' '.join(ev['goal']),
                prerelease_bilateral3=any(all(pre[i:i+3]) for i in range(len(pre)-2)),bilateral_frames=sum(pre),placed16=ev.get('placed16'),
                entry_object_error_cm=a[0,1],entry_hand_error_cm=a[0,2],last_object_error_cm=a[-1,1],last_hand_error_cm=a[-1,2],release_error_cm=ev['error_cm']))
    with (out/'events.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    stats={}
    for label,placed in [('placed',True),('unplaced',False),('terminated_before_readout',None)]:
        q=[v for v in records if v['placed16'] is placed];stats[label]=dict(n=len(q),episodes=len({v['episode'] for v in q}),
            no_sustained_bilateral=sum(not v['prerelease_bilateral3'] for v in q),
            median_entry_object_error_cm=float(np.median([v['entry_object_error_cm'] for v in q])) if q else None,
            median_entry_hand_error_cm=float(np.median([v['entry_hand_error_cm'] for v in q])) if q else None,
            median_release_error_cm=float(np.median([v['release_error_cm'] for v in q])) if q else None)
    result=dict(valid_starts=len(rows),events=len(records),outcomes=stats,
                missing_at_failed_end={v['episode']:v['missing'] for v in rows if not v['success']})
    (out/'verified.json').write_text(json.dumps(result,indent=2));print(stats)
if __name__=='__main__':run(Path(sys.argv[1]))
