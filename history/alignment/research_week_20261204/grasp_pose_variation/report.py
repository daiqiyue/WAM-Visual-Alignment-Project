"""Measure the clean circular orientation support without fitting on validation."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def report(out):
    scores = {}
    sources = {}
    totals = dict(train=0,validation=0)
    for t in range(10):
        p = out/f'task_{t}/labels.json'
        sources[str(p)] = sha256(p.read_bytes()).hexdigest()
        rows = json.loads(p.read_text())
        names, = {tuple(sorted(r['pose_xyzw'])) for r in rows}
        parts = {s:[r for r in rows if r['split']==s] for s in totals}
        for split in totals:
            totals[split]+=len(parts[split])
        for n in names:
            x,y = [Rotation.from_quat([r['pose_xyzw'][n] for r in parts[s]]).as_matrix()
                   for s in ('train','validation')]
            projected = np.linalg.norm(x[:,:2,:],axis=1)
            axis = int(projected.min(0).argmax())
            to_angle = lambda a: np.arctan2(a[:,1,axis],a[:,0,axis])
            tx,vy = to_angle(x),to_angle(y)
            mean = float(np.angle(np.mean(np.exp(1j*tx))))
            err = lambda a: np.abs(np.angle(np.exp(1j*(a-mean))))*180/np.pi
            p90 = float(np.quantile(err(tx),.9))
            support = len(x)>=20 and projected[:,axis].min()>=.8 and p90>=15
            scores[f'{t}/{n}'] = dict(axis=axis,train=len(x),validation=len(y),
                min_train_projection=float(projected[:,axis].min()),train_p90_deviation_deg=p90,
                train_mean=mean,validation_mean_error_deg=float(err(vy).mean()),supported=bool(support))
    assert totals == {'train':308,'validation':70}
    result = dict(totals=totals,roles=scores,supported_roles=sum(s['supported'] for s in scores.values()),
                  source_sha256=sources)
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='source_sha256'},flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]))
