"""Report only verified completed trials, never a Slurm submission as an outcome."""
from collections import Counter
from pathlib import Path
import json
from research_week_20261204.causal_approach.gate import read,sha
HERE=Path(__file__).resolve().parent
def main():
    inputs=[read(f) for f in HERE.glob('GPU_*/receipt_*.json')]
    seen={};counts=Counter()
    for f in sorted(HERE.glob('direct_*/*/*/verified.json')):
        r=read(f);key=r['case'],r['arm']
        assert key not in seen and sha(f.parent/'metadata.json')==r['metadata'] and sha(f.parent/'actions.npy')==r['actions']
        assert read(f.parent/'metadata.json')['status']=='completed'
        seen[key]=True;counts[r['category']]+=1
    s=dict(verified_tasks=sorted(i['task'] for i in inputs),clean_windows=sum(i['rows'] for i in inputs),fit_verified=(HERE/'results/completed.json').is_file(),
           direct_verified=len(seen),planned=120,verified_by_category=dict(counts),complete_audit=(HERE/'development/completed.json').is_file())
    print(json.dumps(s))
if __name__=='__main__':main()
