"""Qualify a task-conditioned spatial search region on untouched clean demonstrations."""

from argparse import ArgumentParser
from math import ceil, pi
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write

from . import probe


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'support_plan.json'
read = probe.read


def freeze():
    assert not PLAN.exists()
    anchors, point_prior = read(probe.PLAN), read(ROOT/'verified.json')
    assert point_prior['plan']==anchors['identity'] and point_prior['validation_scored']==71
    plan=dict(sources={str(f):sha(f) for f in (Path(__file__),probe.PLAN,ROOT/'verified.json')},
              prior=anchors['identity'],coverage_target=.90,axes_scale_floor_m=.0001,
              geometry='Ellipsoid centered at component-wise training median, scaled by marginal P90 minus P10. Radius from the empirical leave-one-out training scores.',
              readout='Held coverage, volume relative to an all-task region, and a cyclic wrong-task control. Grasp command position enters held scoring only.',
              optimizer_updates=0,plus_inputs=0,new_rollouts=0)
    plan['identity']=digest(plan)
    write(PLAN,plan)
    print('CLEAN_GRASP_SUPPORT_LOCKED',plan['identity'],flush=True)


def geometry(targets,floor):
    low,high=np.quantile(targets,(.1,.9),axis=0)
    return np.median(targets,axis=0),np.maximum(high-low,floor)


def calibrate(targets,p):
    center,axes=geometry(targets,p['axes_scale_floor_m'])
    scores=[]
    for i,y in enumerate(targets):
        rest=np.delete(targets,i,axis=0)
        median,scale=geometry(rest,p['axes_scale_floor_m'])
        scores.append(float(np.linalg.norm((y-median)/scale)))
    n=len(scores)
    index=min(n,ceil((n+1)*p['coverage_target']))-1
    radius=sorted(scores)[index]
    assert radius>0
    return dict(n=n,center=center.tolist(),radii=(axes*radius).tolist(),
                volume_m3=float(4*pi*np.prod(axes*radius)/3),loo_scores=scores,threshold_order=index+1)


def contains(region, xyz):
    return bool(np.linalg.norm((xyz-np.asarray(region['center']))/region['radii'])<=1.)


def run():
    p=read(PLAN)
    assert p['identity']==digest({k:v for k,v in p.items() if k!='identity'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    prior=read(probe.PLAN)
    assert prior['identity']==p['prior']
    assert all(sha(f)==h for f,h in prior['sources'].items())
    source=read(ROOT/'verified.json')
    points={task:[] for task in range(10)}
    for row in prior['roster']:
        if row['split']!='train':
            continue
        f=Path(row['parquet'])
        assert sha(f)==row['sha256']
        states,actions=probe.prior.load_episode(f,row['length'])
        event=probe.first_approach(actions)
        assert event is not None
        points[row['task']].append(states[event,:3])
    assert sum(len(x) for x in points.values())==308
    fallback=calibrate(np.concatenate(list(map(np.asarray,points.values()))),p)
    regions={task:calibrate(np.stack(answers),p) for task,answers in points.items()}
    held=[]
    for item in source['rows']:
        task=item['task']
        truth=np.asarray(item['close_position'])
        held.append(dict(episode=item['episode'],task=task,correct_task=contains(regions[task],truth),
                         mismatched_task=contains(regions[(task+1)%10],truth),all_tasks=contains(fallback,truth)))
    assert len(held)==71
    metrics=('correct_task','mismatched_task','all_tasks')
    fractions={task:r['volume_m3']/fallback['volume_m3'] for task,r in regions.items()}
    out=ROOT/'support_verified.json'
    assert not out.exists()
    write(out,dict(plan=p['identity'],training_reference_count=308,held_episode_count=len(held),fallback=fallback,
                   per_task_regions=regions,relative_volume=fractions,median_relative_volume=float(np.median(list(fractions.values()))),
                   held_counts={m:sum(r[m] for r in held) for m in metrics},
                   held_by_task={task:{m:sum(r[m] for r in held if r['task']==task) for m in metrics} for task in regions},
                   rows=held,plus_inputs=0,optimizer_updates=0,new_rollouts=0))
    print('CLEAN_GRASP_SUPPORT_MEASURED',len(held),{m:sum(r[m] for r in held) for m in metrics},
          'relative volume',float(np.median(list(fractions.values()))),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().stage]()
