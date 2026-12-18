"""Diagnose placement geometry on exact old physical replays."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.clean_appearance_router import official_failure_replay as archived
from research_week_20261204.independent_failure_physics import replay as previous


HERE = Path(__file__).resolve().parent
PLAN = HERE/'execution.json'
POSE_LOCK = HERE.parent/'placement_pose_retrieval/expanded_lock.json'
SHARDS = 4
ORIGINAL_PROGRESS = archived.progress


def role_id(goal):
    return '/'.join([goal[0].lower(),*goal[1:]])


def reference(bank):
    roles = {}
    for goal, items in bank.items():
        episodes = defaultdict(list)
        for item in items:
            episodes[item['episode']].append(item['object_relative'])
        values = np.stack([np.median(episode,axis=0) for episode in episodes.values()])
        center = np.median(values,axis=0)
        deviations = values-center
        radial = np.linalg.norm(deviations[:,:2],axis=1)
        height = np.abs(deviations[:,2])
        roles[role_id(goal)] = dict(train_episodes=len(episodes),center=center.tolist(),
                                    horizontal_metres=max(.01,float(np.quantile(radial,.95,method='higher'))),
                                    height_metres=max(.005,float(np.quantile(height,.95,method='higher'))))
    return roles


def freeze():
    from research_week_20261204.placement_pose_retrieval import expanded

    history = previous.checked()
    bank = read(POSE_LOCK)
    assert bank['plus_training_inputs']==0
    assert all(sha(Path(path))==digest for path,digest in bank['sources'].items())
    selected = {k:v for k,v in history['failed_to_anchor'].items()
                if history['cases'][k]['spec']['category']=='Background Textures'}
    assert len(selected)==7 and set(selected)<=set(history['exact_pair_ids'])
    tasks = {history['cases'][name]['spec']['task_index'] for name in selected}
    roles = {}
    files = {Path(__file__),HERE/'protocol.md',HERE/'CPU.sbatch',previous.PLAN,POSE_LOCK,
             Path(expanded.__file__),Path(archived.__file__),ALIGN/'v149_background_contact_replay/replay.py'}
    for task in sorted(tasks):
        library = expanded.original.LIBRARY/f'task_{task}/verified.json'
        raw = read(library)
        _, examples = expanded.expanded_exemplars(task,raw)
        roles[str(task)] = reference(examples)
        files.add(library)
        assert all(x['train_episodes']>=5 for x in roles[str(task)].values())
    plan = {'sources':{str(p):sha(p) for p in files},'pairs':selected,'train_geometry':roles,
            'role_reference_fit_split':'original_train','new_policy_rollouts':0,'plus_training_inputs':0}
    write(PLAN,plan)
    print('Locked placement comparison',len(selected),'physical OOD starts',sum(len(v) for v in roles.values()),
          'clean-trained geometry references',flush=True)


def capture(Trace,position,geometry):
    class PlacementTrace(Trace):
        def __init__(self,env):
            super().__init__(env)
            self.relative = defaultdict(list)
            self.supported = {tuple(goal):geometry[role_id(goal)] for goal in self.goals
                              if role_id(goal) in geometry}

        def record(self,env,close):
            super().record(env,close)
            for goal in self.supported:
                _, subject, receiver = goal
                self.relative[goal].append(position(env,subject)-position(env,receiver))
    return PlacementTrace


def analyse(trace,actions):
    basic = ORIGINAL_PROGRESS(trace)
    opening_actions = np.flatnonzero((actions[:-1,6]>0)&(actions[1:,6]<0))+1
    results = []
    for goal in trace.goals:
        if goal[0].lower() not in ('on','in'):
            continue
        supported = trace.supported.get(tuple(goal))
        moments = np.asarray([s[-1][trace.goals.index(goal)] for s in trace.samples],dtype=bool)
        stage = dict(goal=goal,reached=bool(moments.any()),terminal=bool(moments[-1]),supported=bool(supported))
        if supported is None:
            results.append(stage)
            continue
        residual = np.asarray(trace.relative[tuple(goal)])-supported['center']
        xy = np.linalg.norm(residual[:,:2],axis=1)
        dz = np.abs(residual[:,2])
        subject = trace.names.index(trace.subject_bodies[goal[1]])
        contact = np.asarray([bool(s[0]) and s[1][subject]==3 for s in trace.samples])
        contacts = np.flatnonzero(contact[:-2]&contact[1:-1]&contact[2:])
        stable = np.zeros_like(contact)
        for offset in range(3):
            stable[contacts+offset] = True
        inside_xy = xy<=supported['horizontal_metres']
        inside_z = dz<=supported['height_metres']
        retained = opening_actions[stable[opening_actions]]
        openings = [dict(action_index=int(k),within_xy=bool(inside_xy[k]),within_height=bool(inside_z[k]),
                         xy_error_cm=float(100*xy[k]),height_error_cm=float(100*dz[k]),
                         goal_before_open=bool(moments[k]),goal_true_after=bool(moments[k+1:].any()))
                    for k in retained]
        distances = xy[stable]
        stage.update(acquired=bool(stable.any()), ever_in_xy_when_held=bool((stable&inside_xy).any()),
                     ever_in_both_when_held=bool((stable&inside_xy&inside_z).any()),
                     min_held_xy_cm=float(100*min(distances)) if len(distances) else None,
                     opening_inside=any(e['within_xy'] and e['within_height'] for e in openings),
                     openings=openings)
        results.append(stage)
    return dict(basic,placement=results)


def run(shard,output):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging
    from v149_background_contact_replay import replay as sim
    from research_week_20261204.placement_settle.bank import position

    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    plan = read(PLAN)
    source = previous.checked()
    assert all(sha(Path(k))==v for k,v in plan['sources'].items())
    output.mkdir()
    prepare_simulator_logging(output)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(CONFIG)
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    case_ids = sorted(set(plan['pairs'])|set(plan['pairs'].values()))[shard::SHARDS]
    with (output/'rows.jsonl').open('x') as stream:
        import json
        for cid in case_ids:
            meta = source['cases'][cid]
            geometry = plan['train_geometry'][str(meta['spec']['task_index'])]
            seen = {}
            for order, arms in meta['orders'].items():
                actor=arms['router']
                key=tuple(actor['key'])
                if key not in seen:
                    actions = np.load(actor['actions'],allow_pickle=False)
                    with patch.object(sim,'Trace',capture(sim.Trace,position,geometry)), patch.object(
                        archived,'progress',lambda trace: analyse(trace,actions)
                    ):
                        seen[key] = archived.replay(meta['spec'],actor,env_wrapper.ControlEnv)
                item=dict(case=cid,category=meta['spec']['category'],order=int(order),source=actor['receipt'],
                          result=seen[key])
                stream.write(json.dumps(item,allow_nan=False)+'\n')
                stream.flush()
                print('Exact archived placement',cid,'order',order,flush=True)


def report(root):
    import json
    plan=read(PLAN)
    rows=[json.loads(l) for part in root.glob('shard_*/rows.jsonl') for l in part.read_text().splitlines()]
    assert {(r['case'],r['order']) for r in rows}=={(cid,o) for cid in set(plan['pairs'])|set(plan['pairs'].values()) for o in (0,1)}
    assert len(rows)==len({(r['case'],r['order']) for r in rows})
    counts=defaultdict(Counter)
    for row in rows:
        case=row['category']
        outcome=row['result']['outcome']
        assert outcome==(case=='Clean')
        for m in row['result']['placement']:
            if case!='Clean' and m['terminal']:
                continue
            c=counts[case]
            c['all_placements']+=1
            c['previously_achieved']+=m['reached']
            c['supported']+=m['supported']
            if m['supported']:
                c.update(acquired=int(m['acquired']),held_in_xy=int(m['ever_in_xy_when_held']),
                         held_in_xyz=int(m['ever_in_both_when_held']),opening_inside=int(m['opening_inside']))
    out=root/'verified.json'
    write(out,dict(plan=sha(PLAN),counts=counts,rows=rows,scored_rollouts=0,plus_training_inputs=0))
    print(dict(counts),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run','report'))
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('shard',type=int,nargs='?')
    args=parser.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='run':
        run(args.shard,args.output)
    else:
        report(args.output)
