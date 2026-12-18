"""Measure how much task identity and reset proprioception identify the first grasp approach."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write
from v448_clean_pose_bank_support import probe as prior


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'plan.json'
PHASE = ROOT.parent/'v439_clean_grasp_phase_retrieval/plan.json'
read = prior.read


def first_approach(actions):
    closed = actions[:,6] < .5
    return next((i for i in range(3,len(closed)-5) if not closed[i-3:i].any() and closed[i:i+3].all()),None)


def freeze():
    assert not PLAN.exists()
    samples = np.zeros((13,7))
    samples[:5,6] = 1
    assert first_approach(samples)==5 and first_approach(np.ones_like(samples)) is None
    split, proven, phase = read(prior.SPLIT), read(prior.PLAN), read(PHASE)
    assert phase['dataset']==split['repo_id'] and phase['original_clean_only'] and phase['manifest_revision']==split['revision']
    roster=[]
    for item in sorted(split['episodes'],key=lambda x:x['episode_index']):
        if item['split'] not in ('train','validation'):
            continue
        path = prior.data_path(split['repo_id'],item['episode_index'])
        assert proven['sources'][str(path)]==phase['sources'][str(path)]
        roster.append(dict(episode=item['episode_index'],task=item['task_index'],split=item['split'],
                           length=item['length'],parquet=str(path),sha256=proven['sources'][str(path)]))
    assert Counter(r['split'] for r in roster)=={'train':308,'validation':71}
    plan=dict(roster=roster,sources={str(f):sha(f) for f in (Path(__file__),prior.SPLIT,prior.PLAN,Path(prior.__file__),PHASE)},
              event='Same first three-open followed by three-close demonstration rule as v439. Target is end-effector XYZ when the first sustained close command is issued.',
              query='Initial end-effector XYZ and task identity, without demonstration event time in the query.',
              arms=('initial_position','all_task_centers','matched_task_center','relative_task_offset','nearest_three_starts'),
              neighbors=prior.NBR,coordinate_unit='meters',plus_inputs=0,optimizer_updates=0,new_rollouts=0)
    plan['identity']=digest(plan)
    write(PLAN,plan)
    print('CLEAN_FIRST_APPROACH_GEOMETRY_LOCKED',plan['identity'],flush=True)


def summarize(rows,arm):
    distances=np.asarray([r['errors_m'][arm] for r in rows])
    return dict(n=len(rows),mean_xyz_m=float(distances[:,0].mean()),
                median_xyz_m=float(np.median(distances[:,0])),p90_xyz_m=float(np.quantile(distances[:,0],.9)),
                median_xy_m=float(np.median(distances[:,1])),median_z_m=float(np.median(distances[:,2])))


def run():
    p=read(PLAN)
    assert p['identity']==digest({k:v for k,v in p.items() if k!='identity'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    by_split=defaultdict(list)
    unavailable=[]
    for r in p['roster']:
        f=Path(r['parquet'])
        assert sha(f)==r['sha256']
        positions, actions=prior.load_episode(f,r['length'])
        event=first_approach(actions)
        if event is None:
            unavailable.append(dict(episode=r['episode'],split=r['split'],task=r['task']))
            continue
        by_split[r['split']].append(dict(episode=r['episode'],task=r['task'],event=event,
                                        start=positions[0,:3],target=positions[event,:3]))
    train, held=(by_split[k] for k in ('train','validation'))
    assert not {r['episode'] for r in train}&{r['episode'] for r in held}
    assert len(train)+len(held)+len(unavailable)==len(p['roster'])
    all_center=np.median([r['target'] for r in train],axis=0)
    by_task={task:[r for r in train if r['task']==task] for task in range(10)}
    rows=[]
    for item in held:
        refs=by_task[item['task']]
        assert len(refs)>=p['neighbors']
        target=np.stack([r['target'] for r in refs])
        start=np.stack([r['start'] for r in refs])
        distances=np.linalg.norm(start-item['start'],axis=1)
        near=np.argsort(distances,kind='stable')[:p['neighbors']]
        predictions=dict(initial_position=item['start'],all_task_centers=all_center,
                         matched_task_center=np.median(target,axis=0),
                         relative_task_offset=item['start']+np.median(target-start,axis=0),
                         nearest_three_starts=np.median(target[near],axis=0))
        errors={}
        for name,estimate in predictions.items():
            delta=estimate-item['target']
            errors[name]=[float(np.linalg.norm(delta)),float(np.linalg.norm(delta[:2])),float(abs(delta[2]))]
        rows.append(dict(episode=item['episode'],task=item['task'],close_step=item['event'],start=item['start'].tolist(),
                         close_position=item['target'].tolist(),nearest_initial_xyz_m=float(distances[near[0]]),
                         neighbor_episodes=[refs[i]['episode'] for i in near],errors_m=errors))
    groups={str(task):[r for r in rows if r['task']==task] for task in range(10)}
    assert all(groups.values())
    report=ROOT/'verified.json'
    assert not report.exists()
    write(report,dict(plan=p['identity'],original_clean_episodes=len(p['roster']),references=len(train),
                      validation_scored=len(held),event_unavailable=unavailable,optimizer_updates=0,plus_inputs=0,new_rollouts=0,
                      overall={arm:summarize(rows,arm) for arm in p['arms']},
                      by_task={k:{arm:summarize(g,arm) for arm in p['arms']} for k,g in groups.items()},rows=rows))
    print('CLEAN_FIRST_APPROACH_GEOMETRY_MEASURED',len(train),len(held),len(unavailable),
          {arm:round(summarize(rows,arm)['median_xyz_m'],6) for arm in p['arms']},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().stage]()
