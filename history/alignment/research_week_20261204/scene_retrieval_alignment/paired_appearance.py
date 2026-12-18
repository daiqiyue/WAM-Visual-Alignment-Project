import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

def appearance(here):
    groups=defaultdict(dict)
    for p in here.glob('direct_*/completed.json'):
        for r in json.loads(p.read_bytes())['rows']:
            cell=groups[(r['task'],r['arm'])]
            assert r['category'] not in cell
            cell[r['category']]=r
    model=json.loads((here.parent/'scene_visual/GPU_7557977/models.json').read_bytes())
    by_id={r['case_id']:r for r in json.loads((here.parent/'motion_direct/lock.json').read_bytes())['cases']}
    names=json.loads((here.parent/'motion_direct/clean_motion_weights.json').read_bytes())['instruction_map']
    out=[]
    for (task,arm),cases in sorted(groups.items()):
        clean=cases['Clean']
        for cat,r in cases.items():
            if cat=='Clean':continue
            # Only compare physical starts already verified identical in serialized representation.
            assert clean['initial']==r['initial']
            bank_task=names[json.loads(Path(by_id[clean['case']]['canonical_start_reference']).read_bytes())['instruction']]
            mask=[not item['fixed'] for item in model[str(bank_task)]]
            shift=np.linalg.norm(np.asarray(r['scene_xyz'])-clean['scene_xyz'],axis=1)[mask]
            out.append(dict(task=task,arm=arm,cat=cat,clean_case=clean['case'],case=r['case'],initial=r['initial'],
                changed_donor=int(r['source']!=clean['source']),mean_layout_shift_cm=100*float(shift.mean()),
                clean_success=clean['success'],perturbed_success=r['success'],delta=r['success']-clean['success'],
                same_actions=int(r['actions']==clean['actions'])))
    assert len(out)==90
    with (here/'results/appearance_pairs.csv').open('w') as f:
        d=csv.DictWriter(f,fieldnames=list(out[0]));d.writeheader();d.writerows(out)
    return {cat:{'matched_starts':len(v),'donor_changed':sum(r['changed_donor'] for r in v),
        'mean_shift_cm':np.mean([r['mean_layout_shift_cm'] for r in v]),'lost_success':sum(r['delta']<0 for r in v),
        'gained_success':sum(r['delta']>0 for r in v)} for cat in ('Light Conditions','Background Textures','Sensor Noise')
        if (v:=[r for r in out if r['arm']=='rank' and r['cat']==cat])}
