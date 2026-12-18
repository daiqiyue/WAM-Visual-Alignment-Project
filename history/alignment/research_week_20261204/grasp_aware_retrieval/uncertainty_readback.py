"""Measure clean calibration and resolution from frozen posterior traces."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
VISUAL = HERE.parent/'scene_visual'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def stats(rows):
    a = np.array([[r['variance'],r['squared_error']] for r in rows])
    return dict(n=len(rows), empirical_rmse_cm=float(100*np.sqrt(a[:,1].mean())),
                predicted_radius_cm=float(100*np.sqrt(a[:,0].mean())),
                correlation=float(spearmanr(a[:,0],a[:,1]).statistic) if len(a)>2 else None)


def analyze(run):
    manifest = read(run/'verified.json')
    scale = manifest['scale']
    path = run/'validation_trace.json'
    assert manifest['assets'][str(path)]==sha(path)
    variance = read(path)
    model = VISUAL/'GPU_7557977'
    p = model/'validation_predictions.json'
    assert read(model/'verified.json')['assets'][str(p)]==sha(p)
    means = read(p)
    output = []
    per_task = defaultdict(list)
    for t in range(10):
        f = VISUAL/f'bank_7557976/task_{t}/validation_labels.json'
        meta = read(f.parent/'verified.json')
        assert meta['labels']==sha(f)
        for e, y in read(f).items():
            assert variance[e]['task']==means[e]['task']==t
            trace = variance[e]['trace']
            mse = np.square(np.asarray(y)[:,:2]-np.asarray(means[e]['dino'])[:,:2]).sum(1)
            for name,v,err in zip(meta['names'],trace,mse):
                if not v:
                    continue
                row = dict(task=t,episode=int(e),landmark=name,variance=float(v*scale),squared_error=float(err))
                output.append(row)
                per_task[t].append(row)
    assert len({r['episode'] for r in output})==70
    ordered = sorted(output,key=lambda r:r['variance'])
    bins = [stats([ordered[int(i)] for i in indexes]) for indexes in np.array_split(np.arange(len(output)),4)]
    summary = dict(episodes=70, training_trace_scale=scale, validation=stats(output),
                   by_uncertainty_quartile=bins,by_task={t:stats(v) for t,v in per_task.items()},
                   note='Descriptive clean audit only. Multiple landmarks per episode are correlated.')
    with (HERE/'uncertainty_readback.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    (HERE/'uncertainty_readback.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
