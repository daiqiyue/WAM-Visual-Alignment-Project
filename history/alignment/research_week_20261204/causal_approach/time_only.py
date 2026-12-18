"""Matched loss and trigger rule with elapsed time as the only varying input."""
import csv,json,sys
import numpy as np
from .gate import HERE,read,sha,save_csv,train,score,timeline

def main(job):
    d=HERE/('CPU_'+job);out=HERE/('stage_'+job)
    rows=[]
    for task in range(10):
        f=d/f'task_{task}.json';assert sha(f)==read(d/f'receipt_{task}.json')['sha256']
        records=[dict(r,observations=np.zeros_like(r['observations'])) for r in read(f)]
        params=train([r for r in records if r['split']=='train'])
        for r in records:
            if r['split']!='validation':continue
            x,t=timeline(r);possible=t[score(x,params)>=.5];trig=int(possible[0]) if len(possible) else None
            ticks=[] if trig is None else [v for v in (trig,trig+8,trig+16) if v+3<r['steps']]
            rows.append(dict(task=task,episode=r['episode'],trigger=trig,windows=len(ticks),hits=sum(r['contact']-24<=v<r['contact'] for v in ticks),after_contact=sum(v>=r['contact'] for v in ticks)))
    save_csv(out/'matched_time_only.csv',rows)
    hits=sum(r['hits'] for r in rows);n=sum(r['windows'] for r in rows);late=sum(r['after_contact'] for r in rows)
    (out/'matched_time_only.json').write_text(json.dumps(dict(hits=hits,windows=n,after_contact=late,episodes=len(rows)),indent=2))
    print(hits,n,late)
if __name__=='__main__':main(sys.argv[1])
