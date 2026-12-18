"""Pair target acquisition and success for every direct trajectory."""
import json
from pathlib import Path
from .detector import HERE,rows,dump_rows,sha

def main():
    by={}
    for f in HERE.glob('phys_*/physical.json'):
        r=json.loads(f.read_bytes());cases=f.parent/'cases.csv';assert sha(cases)==r['cases']
        for v in rows(cases):by[v['case'],v['arm']]=v
    assert len(by)==240
    actions=rows(HERE.parent/'overdue_acquisition/results/cases.csv')
    result=[];comparisons={}
    for a in ('donor','fixed24','observed','until_end','overdue'):
        part=[]
        for row in actions:
            if row['category']=='Clean':continue
            cid=row['case'];n=by[cid,'native'];c=by[cid,a]
            item=dict(case=cid,category=row['category'],arm=a,original_grasp=n['confirmed'],candidate_grasp=c['confirmed'],
                  original_success=int(n['success']),candidate_success=int(c['success']),overdue_warning=row['warning'],
                  grasp_gain=int(not n['confirmed'] and bool(c['confirmed'])),grasp_loss=int(bool(n['confirmed']) and not c['confirmed']))
            result.append(item);part.append(item)
        comparisons[a]=dict(gained_grasp=sum(r['grasp_gain'] for r in part),lost_grasp=sum(r['grasp_loss'] for r in part),
               grasps=sum(bool(r['candidate_grasp']) for r in part),successes=sum(r['candidate_success'] for r in part))
    dump_rows(HERE/'results/paired_physics.csv',result)
    (HERE/'results/paired_physics.json').write_text(json.dumps(comparisons,indent=2))
    print(comparisons)

if __name__=='__main__':main()
