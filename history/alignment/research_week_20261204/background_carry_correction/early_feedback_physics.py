"""Measure where the early feedback arms diverge at matched placements."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from unittest.mock import patch

import numpy as np

from research_week_20261204.background_placement_geometry import replay as geometry
from research_week_20261204.clean_appearance_router import official_failure_replay as archived
from .early_feedback import HERE, LOCK, confirmation, placement, read, sha, write


PLAN = HERE/'early_feedback_physics_execution.json'
RESULT = HERE/'early_feedback_results/verified.json'
ARMS = ('original','proprio','visual')
SHARDS = 4


def freeze():
    assert not PLAN.exists()
    observed, experiment = read(RESULT), read(LOCK)
    assert observed['lock']==sha(LOCK) and observed['actual_rollouts']==80 and observed['plus_training_inputs']==0
    names_path = Path(confirmation.renderer.checked_lock()['instruction_map'])
    names = read(names_path)['instruction_map']
    files = {Path(__file__),HERE/'EARLY_FEEDBACK_PHYSICS.sbatch',HERE/'early_feedback_physics.md',
             RESULT,LOCK,names_path,placement.LOCK,placement.TERMINAL,Path(archived.__file__),Path(geometry.__file__)}
    cases, maps = {}, {}
    for entry in observed['rows']:
        if not (entry['proprio_changed'] or entry['visual_changed']
                or entry['category']=='Background Textures' and not entry['original']):
            continue
        cid = entry['case']
        case = experiment['cases'][cid]
        arms = {k:Path(entry[k+'_receipt']) for k in ARMS}
        refs = {k:read(p) for k,p in arms.items()}
        starts = [r['first'] for r in refs.values()]
        assert starts[0]==starts[1]==starts[2]
        task = names[starts[0]['instruction']]
        if task not in maps:
            library = placement.original.LIBRARY/f'task_{task}'/'verified.json'
            windows, roles = placement.expanded_exemplars(task, read(library))
            maps[task] = windows, geometry.reference(roles)
            files.add(library)
        windows, role_reference = maps[task]
        events = {}
        for arm in ARMS:
            path = arms[arm]
            assert refs[arm]['case']==cid and refs[arm]['success']==bool(entry[arm])
            assert all(sha(path.with_name(name))==refs[arm]['assets'][name]
                       for name in ('actions.npy','initial_sim_state.npy'))
            files.update((path,path.with_name('actions.npy'),path.with_name('initial_sim_state.npy')))
            if arm=='original':
                continue
            feedback = path.with_name('feedback.json')
            details = read(feedback)
            assert details['case']==cid and details['arm']==arm
            files.add(feedback)
            for change in details['changes']:
                release, donor = change['release'], change['donor']
                goal = change['role']
                prior = windows[donor][release]
                assert prior['goal']==goal and change['first']<release
                key = (release,donor,*goal)
                event = events.setdefault(key,dict(release=release,donor=donor,goal=goal,
                                                    donor_release=prior['object_relative'],changed={}))
                event['changed'].setdefault(arm,change['first'])
        cases[cid] = dict(case=case,clean_task=task,actors={k:str(path) for k,path in arms.items()},
                          release_events=list(events.values()),references=role_reference,
                          changed=bool(events),archived_success=bool(entry['original']))
    assert sum(row['changed'] for row in cases.values())==sum(
        r['proprio_changed'] or r['visual_changed'] for r in observed['rows'])
    assert sum(not r['archived_success'] and r['case']['category']=='Background Textures' for r in cases.values())==7
    write(PLAN,dict(dataset='exposed development archived trajectories',cases=cases,
                    sources={str(p):sha(p) for p in files},plus_training_inputs=0,new_policy_rollouts=0))
    print('Locked early feedback physical readback',len(cases),'starts',sha(PLAN),flush=True)


def metric(trace, actions, event):
    at = event['release']
    goal = tuple(event['goal'])
    role = trace.supported[goal]
    attained = np.asarray([s[-1][trace.goals.index(list(goal))] for s in trace.samples],dtype=bool)
    row = dict(at=at,observed=at<len(actions),terminal_goal=bool(attained[-1]),
               reached_goal=bool(attained.any()),goal_before_index=bool(attained[:at+1].any()))
    if at>=len(actions):
        return row
    subject = trace.names.index(trace.subject_bodies[goal[1]])
    held = all(bool(sample[0]) and sample[1][subject]==3 for sample in trace.samples[at-2:at+1])
    opened = actions[at-1,6]>0 and actions[at,6]<0
    value = trace.relative[goal][at]
    donor_delta = value-np.asarray(event['donor_release'])
    role_delta = value-np.asarray(role['center'])
    row.update(stably_held=bool(held),opened=bool(opened),goals_after_open=bool(attained[at+1:].any()),
               donor_xy_cm=float(np.linalg.norm(donor_delta[:2])*100),donor_height_cm=float(abs(donor_delta[2])*100),
               role_xy_cm=float(np.linalg.norm(role_delta[:2])*100),role_height_cm=float(abs(role_delta[2])*100),
               donor_error_cm=(100*donor_delta).tolist(),role_error_cm=(100*role_delta).tolist(),
               role_inside=bool(np.linalg.norm(role_delta[:2])<=role['horizontal_metres']
                                and abs(role_delta[2])<=role['height_metres']))
    return row


def read_case(meta, environment):
    from research_week_20261204.placement_settle.bank import position
    from v149_background_contact_replay import replay as sim

    outcomes = {}
    readings = defaultdict(dict)
    for arm,path in meta['actors'].items():
        path = Path(path)
        paths = dict(receipt=str(path),actions=str(path.with_name('actions.npy')),
                     initial=str(path.with_name('initial_sim_state.npy')))
        actions = np.load(paths['actions'],allow_pickle=False)

        def measurements(trace):
            return dict(release=[metric(trace,actions,event) for event in meta['release_events']])

        with patch.object(sim,'Trace',geometry.capture(sim.Trace,position,meta['references'])), patch.object(
            archived,'progress',measurements
        ):
            done = archived.replay(meta['case'],paths,environment)
        outcomes[arm] = done['outcome']
        for j, reading in enumerate(done['release']):
            readings[j][arm] = reading
    return dict(case=meta['case']['case_id'],category=meta['case']['category'],changed=meta['changed'],
                outcomes=outcomes,events=[dict(r,arms=readings[j]) for j,r in enumerate(meta['release_events'])])


def run(root,slot):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    plan = read(PLAN)
    assert all(sha(Path(p))==v for p,v in plan['sources'].items())
    root.mkdir()
    prepare_simulator_logging(root)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs import env_wrapper
    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    for cid in sorted(plan['cases'])[slot::SHARDS]:
        row = read_case(plan['cases'][cid],env_wrapper.ControlEnv)
        write(root/f'{cid}.json',row)
        print('Verified archived early feedback physics',cid,len(row['events']),flush=True)


def report(root):
    plan = read(PLAN)
    rows = [read(p) for p in sorted(root.glob('part_*/*.json'))]
    assert len(rows)==len(plan['cases']) and set(r['case'] for r in rows)==set(plan['cases'])
    groups = {}
    for category in ('Clean','Background Textures'):
        group = [r for r in rows if r['category']==category]
        extended = [event for row in group for event in row['events']]
        matched = [event for event in extended if all(a['observed'] and a['opened'] and a['stably_held']
                                                       for a in event['arms'].values())]
        metrics = ('donor_xy_cm','donor_height_cm','role_xy_cm','role_height_cm')
        values = {arm:{k:mean(e['arms'][arm][k] for e in matched) for k in metrics}
                  for arm in ARMS} if matched else {}
        pairs = {arm:{k:median(e['arms'][arm][k]-e['arms']['original'][k] for e in matched) for k in metrics}
                 for arm in ('proprio','visual')} if matched else {}
        arm_counts = {}
        for arm in ARMS:
            arm_counts[arm] = dict(Counter('ended_before_release' if not e['arms'][arm]['observed'] else
                                          'different_opening' if not e['arms'][arm]['opened'] else
                                          'held_at_opening' if e['arms'][arm]['stably_held'] else 'unheld_at_opening'
                                          for e in extended))
        groups[category] = dict(cases=len(group),changed=sum(r['changed'] for r in group),planned_events=len(extended),
                                matched_held_events=len(matched),mean_error_cm=values,
                                median_paired_change_cm=pairs,opening_status=arm_counts)
    write(root/'verified.json',dict(lock=sha(PLAN),rows=rows,groups=groups,new_policy_rollouts=0,plus_training_inputs=0))
    print(groups,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    cli.add_argument('out',type=Path,nargs='?')
    cli.add_argument('slot',type=int,nargs='?')
    args = cli.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='run':
        run(args.out,args.slot)
    else:
        report(args.out)
