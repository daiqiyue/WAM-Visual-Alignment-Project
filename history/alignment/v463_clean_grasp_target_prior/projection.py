"""Check whether clean-derived approach regions cover exposed background target pixels."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write
from v142_projected_grasp.camera_geometry import project

from . import probe


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'projection_plan.json'
SUPPORT = ROOT/'support_verified.json'
TARGET = ROOT.parent/'v433_motion_readout_development/target_coverage.json'
CAMERA = ROOT.parent/'v142_projected_grasp/RGB_7196271/completed.json'
REPLAY = ROOT.parent/'v415_visual_recovery_bound/plan.json'
IDENTITY = ROOT.parent/'v454_task_identity_audit/task_identity.json'
GRID = 14
IMAGE = 256
read = probe.read


def freeze():
    assert not PLAN.exists()
    regions, target, axes = read(SUPPORT), read(TARGET), read(CAMERA)['raw_and_policy_axis_signs']
    assert regions['optimizer_updates']==regions['plus_inputs']==0 and regions['held_episode_count']==71
    assert axes=={'raw':[1,1],'policy':[-1,-1]}
    cases = [(r['case'],r['step']) for r in target['rows']]
    assert len(cases)==len(set(cases))==48
    plan=dict(sources={str(f):sha(f) for f in (Path(__file__),SUPPORT,TARGET,CAMERA,REPLAY,IDENTITY)},
              cases=cases,geometry='Project eight corners of a bounding box around the clean approach ellipsoid into the actual calibrated exterior camera. Keep intersected cells of the native 14x14 grid.',
              control='Wrong-task region, shared all-task envelope, and seven-cell planar roll of the matched region with identical area.',
              labels='Archived centre of the first movable target chosen by the prior diagnostic, at both fixed replay times. This is a 2D point readout.',
              qualification='Background development diagnostic only. Camera data provide calibration. Archived target locations are used solely to measure region coverage.',
              plus_fit_inputs=0,optimizer_updates=0,new_rollouts=0)
    plan['identity']=digest(plan)
    write(PLAN,plan)
    print('CLEAN_GRASP_PROJECTION_LOCKED',plan['identity'],flush=True)


def project_cells(region,camera):
    center,radii=(np.asarray(region[k]) for k in ('center','radii'))
    xyz,rotation=(np.asarray(camera[k]) for k in ('world_xyz','world_rotation'))
    pixels=[]
    for sign in product((-1,1),repeat=3):
        _, normalized, depth=project(center+np.asarray(sign)*radii,xyz,rotation,camera['fovy'])
        if depth<=0:
            return np.ones((GRID,GRID),dtype=bool),True
        pixels.append((1-np.asarray(normalized))*IMAGE/2)
    box=np.asarray(pixels)
    minimum, maximum = box.min(axis=0),box.max(axis=0)
    if np.any(maximum<0) or np.any(minimum>=IMAGE):
        return np.zeros((GRID,GRID),dtype=bool),False
    lo,hi=(np.clip(np.floor(v*GRID/IMAGE).astype(int),0,GRID-1) for v in (minimum,maximum))
    mask=np.zeros((GRID,GRID),dtype=bool)
    mask[lo[1]:hi[1]+1,lo[0]:hi[0]+1]=True
    return mask,False


def run():
    p=read(PLAN)
    assert p['identity']==digest({k:v for k,v in p.items() if k!='identity'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    source,support,identity = read(TARGET),read(SUPPORT),read(IDENTITY)
    replay=read(REPLAY)['cases']
    rows=[]
    for item in source['rows']:
        case=item['case']
        row=identity['cases'][case]
        assert row['category']=='Background Textures'
        task=row['reference_task']
        mapping=identity['benchmark_to_training'][str(row['benchmark_task'])]
        assert task==mapping['train_task']
        calibration=source['verified_cameras'][replay[case]['plus_bddl']]
        assert calibration['instruction']==mapping['instruction']
        camera=calibration['camera']
        mask,fallback=project_cells(support['per_task_regions'][str(task)],camera)
        wrong,_=project_cells(support['per_task_regions'][str((task+1)%10)],camera)
        union,_=project_cells(support['fallback'],camera)
        options=dict(task_region=mask,shifted_task_region=np.roll(mask,(7,7),axis=(0,1)),wrong_task=wrong,all_task_region=union)
        cell=None
        if item['in_view']:
            x,y=np.clip(np.floor((np.asarray(item['projected_center_xy_px'])+.5)*GRID/IMAGE).astype(int),0,GRID-1)
            cell=(y,x)
        rows.append(dict(case=case,step=item['step'],target=item['object'],task=task,visible=item['in_view'],
                         target_cell=list(map(int,cell)) if cell else None,behind_camera_fallback=fallback,
                         arms={name:dict(cells=int(m.sum()),hit=bool(m[cell]) if cell is not None else None)
                               for name,m in options.items()}))
    assert [[r['case'],r['step']] for r in rows]==p['cases']
    summary={}
    for step in (64,192):
        cohort=[r for r in rows if r['step']==step]
        visible=[r for r in cohort if r['visible']]
        assert len(cohort)==24
        summary[step]=dict(visible=len(visible),total=len(cohort),arms={name:dict(median_cells=float(np.median([r['arms'][name]['cells'] for r in cohort])),
                    hits=sum(r['arms'][name]['hit'] for r in visible)) for name in cohort[0]['arms']})
    out=ROOT/'projection_verified.json'
    assert not out.exists()
    write(out,dict(plan=p['identity'],summary=summary,rows=rows,scope='48 already-exposed visual development frames',
                   plus_fit_inputs=0,optimizer_updates=0,new_rollouts=0))
    print('CLEAN_GRASP_PROJECTION_MEASURED',summary,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().stage]()
