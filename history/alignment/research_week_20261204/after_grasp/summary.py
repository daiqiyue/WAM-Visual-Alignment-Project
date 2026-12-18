"""Pair the locked exposed task starts and report task-cluster intervals."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

def summarize(folder):
    with (folder/'results/cases.csv').open() as f:
        rows=list(csv.DictReader(f))
    controls=[k for k in ('native','prior','mean','shuffled','dino_shuffled','short_dino') if k in rows[0]]
    table={}
    for c in controls:
        results={}
        for category in ('Clean','OOD'):
            rr=[r for r in rows if (r['category']!='Clean' if category=='OOD' else r['category']=='Clean')]
            ids=sorted(set(int(r['task']) for r in rr));assert ids==list(range(10))
            d=np.array([[int(r['dino'])-int(r[c]) for r in rr if int(r['task'])==t] for t in ids])
            assert d.shape==(10,3 if category=='OOD' else 1)
            draws=np.random.default_rng(184).integers(0,10,(20000,10))
            interval=np.percentile(d.mean(1)[draws].mean(1)*100,[2.5,97.5])
            results[category]=dict(n=d.size,won=int((d>0).sum()),lost=int((d<0).sum()),
                     net_pp=100*d.mean(),task_bootstrap_95pp=interval.tolist())
        table[c]=results
    (folder/'results/paired_intervals.json').write_text(json.dumps(dict(scope='exposed development, descriptive, single fitted policy',comparisons=table),indent=2))
if __name__=='__main__':summarize(Path(sys.argv[1]))
