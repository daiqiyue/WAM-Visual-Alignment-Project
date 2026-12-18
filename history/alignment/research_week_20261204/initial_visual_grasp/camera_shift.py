"""Quantify first-frame prediction shifts on same-task clean/perturbed physical pairs."""
import csv
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent

def run():
    path,=HERE.glob('physics_*/verified.json')
    with (path.parent/'cases.csv').open() as f:
        rows=list(csv.DictReader(f))
    clean={(r['arm'],r['task']):r for r in rows if r['category']=='Clean'}
    data=[]
    for r in rows:
        if r['category']=='Clean':
            continue
        c=clean[r['arm'],r['task']]
        point=lambda x,k:np.array(json.loads(x[k]))
        distance=lambda k:100*np.linalg.norm(point(r,k)-point(c,k))
        data.append(dict(case=r['case'],arm=r['arm'],category=r['category'],
                    target_shift_cm=distance('target_xyz'),estimate_shift_cm=distance('predicted_xyz'),
                    same_physics_start=int(r['initial']==c['initial']),clean_error_cm=float(c['cm']),perturbed_error_cm=float(r['cm'])))
    assert len(data)==90
    out=HERE/'results'
    with (out/'first_frame_shift.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    summary={}
    for cat in sorted(set(r['category'] for r in data)):
        cells=[r for r in data if r['category']==cat and r['arm']=='dino']
        assert len(cells)==10
        exact=[r for r in cells if r['same_physics_start'] and r['target_shift_cm']<1e-6]
        summary[cat]=dict(n=10,exact_physics_and_target=len(exact),max_target_shift_cm=max(r['target_shift_cm'] for r in cells),
            mean_prediction_shift_cm_exact=float(np.mean([r['estimate_shift_cm'] for r in exact])) if exact else None,
            mean_clean_error_cm=np.mean([r['clean_error_cm'] for r in cells]),mean_perturbed_error_cm=np.mean([r['perturbed_error_cm'] for r in cells]))
    (out/'first_frame_shift.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    run()
