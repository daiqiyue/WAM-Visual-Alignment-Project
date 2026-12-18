"""Measure clean 3D late-carry label coverage and within-grasp variation."""
from collections import defaultdict,Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def run(out):
    held={}
    roles=defaultdict(list)
    assets={}
    skipped=Counter()
    ids=set()
    for t in range(10):
        p=out/f'task_{t}/labels.json'
        r=json.loads(p.read_text())
        assets[str(p.resolve())]=sha256(p.read_bytes()).hexdigest()
        ids.update(r['trained_ids'])
        skipped.update(r['missing'])
        for v in r['rows']:
            e=v['episode']
            assert e in r['trained_ids']
            key=(e,v['phase'],tuple(v['goal']))
            trow=held.setdefault(key,{})
            assert v['lead'] not in trow
            trow[v['lead']]=v
            roles[f"{t}/{v['goal'][1]}"].append(v)
    assert len(ids)==308
    def describe(x):
        return dict(n=len(x),median_cm=float(100*np.median(x)),p90_cm=float(100*np.quantile(x,.9)),max_cm=float(100*np.max(x))) if x else None
    result={}
    for g,vs in sorted(roles.items()):
        r=np.asarray([v['local'] for v in vs])
        c=np.median(r,axis=0)
        diff=np.linalg.norm(r-c,axis=1)
        result[g]=dict(rows=len(vs),episodes=len({v['episode'] for v in vs}),
            world_from_receiver=describe([np.linalg.norm(np.asarray(v['xyz'])-v['receiver']) for v in vs]),
            local_centroid=c.tolist(),local_deviation=describe(diff.tolist()))
    drift=[np.linalg.norm(np.asarray(v[0]['local'])-v[16]['local']) for v in held.values()
           if 0 in v and 16 in v]
    result=dict(training_ids=len(ids),events=len(held),samples=sum(len(v) for v in held.values()),
                skipped=dict(skipped),groups=result,relative_drift_to_release=describe(drift),assets=assets)
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k not in ('assets','groups')},flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
