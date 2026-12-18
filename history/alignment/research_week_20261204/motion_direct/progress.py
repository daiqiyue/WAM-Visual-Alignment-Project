"""Count only trials with independently readable simulator outcomes and action artifacts."""
import json
from collections import Counter
from pathlib import Path
import hashlib
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
JOBS={'Clean':'7550816','Background Textures':'7550817','Light Conditions':'7550790','Sensor Noise':'7550791'}

def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def collect():
    cases={v['case_id']:v for v in read(HERE/'lock.json')['cases']}
    results={}
    seen=set()
    for cat,job in JOBS.items():
        out=HERE/('GPU_'+job)
        successes=Counter();counts=Counter();paired={};triggers=[]
        for f in sorted(out.glob('*/*/verified.json')):
            r=read(f);a,c=r['arm'],r['case'];d=f.parent
            assert (a,c) not in seen and cases[c]['category']==cat and r['category']==cat
            seen.add((a,c));assert sha(d/'actions.npy')==r['actions_sha256'] and sha(d/'metadata.json')==r['metadata_sha256']
            m=read(d/'metadata.json');assert m['status']=='completed' and r['success']==int(m['success']) and m['steps']==r['steps']
            successes[a]+=r['success'];counts[a]+=1;paired.setdefault(c,set()).add(a)
            if r['intervention']:triggers.append(r['intervention']['step'])
        in_trial=[]
        for f in out.glob('*/*/action_trace.jsonl'):
            if not (f.parent/'verified.json').exists():in_trial.append(dict(case=f.parent.name,arm=f.parent.parent.name,action_chunks=len(f.read_text().splitlines())))
        results[cat]=dict(job=job,verified=dict(counts),successful=dict(successes),complete_triplets=sum(len(v)==3 for v in paired.values()),interventions=len(triggers),open_traces=in_trial)
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),verified=len(seen),planned=120,categories=results)
    tmp=HERE/'.progress.partial';tmp.write_text(json.dumps(receipt,indent=2));tmp.replace(HERE/'progress.json')
    return receipt
if __name__=='__main__':print(json.dumps(collect(),indent=2))
