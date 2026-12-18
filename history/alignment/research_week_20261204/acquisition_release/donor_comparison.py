"""Historical whole-episode wrist donor on the locked direct test starts."""
import json
from pathlib import Path
import numpy as np
from .detector import HERE,W,sha,dump_rows

def read(f):return json.loads(Path(f).read_bytes())

def main():
    a=W.parent
    source=a/'v119_wrist_change/paired_eval/20000/summary.json'
    checkpoint=read(a/'v326_native_wrist_checkpoint_mix/plan.json')['donor']['receipt']['sha256']
    donor={r['case_id']:r for r in read(source)['rows'] if r['arm']=='change_weighted_wrist'}
    anchor={r['case_id']:r for r in read(a/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    rows=[]
    for c in read(W/'motion_direct/lock.json')['cases']:
        cid=c['case_id'];x,y=anchor[cid],donor[cid]
        for key in ('policy_seed','category','init_state_id','task','protocol_sha256'):
            assert x[key]==y[key]
        assert y['checkpoint_sha256']==checkpoint and x['policy_seed']==7
        xf,yf=map(lambda r:Path(r['metadata']).parent,(x,y))
        for r,f in ((x,xf),(y,yf)):
            assert sha(f/'metadata.json')==r['metadata_sha256'] and sha(f/'actions.npy')==r['executed_action_array_sha256']
        np.testing.assert_array_equal(np.load(xf/'initial_sim_state.npy'),np.load(yf/'initial_sim_state.npy'))
        rows.append(dict(case=cid,category=c['category'],anchor=int(x['success']),donor=int(y['success']),donor_metadata=y['metadata_sha256']))
    dump_rows(HERE/'historical_donor.csv',rows)
    totals={}
    for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        group=[r for r in rows if (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
        totals[cat]=dict(n=len(group),anchor=sum(r['anchor'] for r in group),donor=sum(r['donor'] for r in group),
                         either=sum(r['donor'] or r['anchor'] for r in group),both=sum(r['donor'] and r['anchor'] for r in group))
    (HERE/'historical_donor.json').write_text(json.dumps(dict(totals=totals,cases=sha(HERE/'historical_donor.csv'),donor=checkpoint),indent=2))
    print(totals)
if __name__=='__main__':main()
