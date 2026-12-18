"""Test earlier horizontal correction on the fixed paired physics replays."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np

from research_week_20261204.background_placement_geometry import canonical, replay
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import official_failure_replay as archived


HERE = Path(__file__).resolve().parent
PLAN = HERE/'execution.json'
RESULT = canonical.HERE/'canonical_CPU_7594225/verified.json'
SHARDS = 4
WINDOWS = {'late':16,'earlier':64}
MAX_CORRECTION_METRES = .05


def freeze():
    source=read(canonical.PLAN)
    study=read(RESULT)
    assert study['plan']==sha(canonical.PLAN) and study['scored_rollouts']==study['plus_training_inputs']==0
    assert len(source['pairs'])==7 and len(source['order_three_case_records'])==14
    files=[Path(__file__),HERE/'protocol.md',HERE/'CPU.sbatch',canonical.PLAN,RESULT,Path(replay.__file__),
           Path(archived.__file__)]
    files.extend(Path(v['router'][name]) for record in source['order_three_case_records'].values()
                 for v in record['orders'].values() for name in ('receipt','actions','initial'))
    write(PLAN,dict(sources={str(p):sha(p) for p in files},cases=sorted(source['order_three_case_records']),
                    orders=source['orders'],horizontal_windows=WINDOWS,vertical_window=16,
                    capped_metres=MAX_CORRECTION_METRES,plus_training_inputs=0,new_policy_rollouts=0))
    print('Frozen 42 archived conditions for the carry correction',sha(PLAN),flush=True)


def cap(vector, maximum):
    radius=float(np.linalg.norm(vector))
    return vector.copy() if radius<=maximum else vector*(maximum/radius)


def ramp(index, opening, width):
    phase=np.clip((index-opening+width+1)/width,0.,1.)
    return phase*phase*(3-2*phase)


def placement_windows(trace, commands):
    openings=np.flatnonzero((commands[:-1,6]>0)&(commands[1:,6]<0))+1
    all_samples=np.asarray([p[-1] for p in trace.samples],dtype=bool)
    choices=[]
    for index in openings:
        if index<2:
            continue
        eligible=[]
        for goal, region in trace.supported.items():
            body=trace.names.index(trace.subject_bodies[goal[1]])
            held=all(trace.samples[t][0] and trace.samples[t][1][body]==3 for t in range(index-2,index+1))
            unmet=not all_samples[index,trace.goals.index(list(goal))]
            if held and unmet:
                anchor=np.asarray(trace.relative[goal])
                offset=cap(np.asarray(region['center'])-anchor[index],MAX_CORRECTION_METRES)
                eligible.append((goal,anchor,offset))
        if len(eligible)==1:
            goal, anchor, offset=eligible[0]
            choices.append(dict(opening=int(index),goal=goal,anchor=anchor,offset=offset))
    return choices


def baseline(spec, paths, environment, geometry, commands):
    from v149_background_contact_replay import replay as sim
    from research_week_20261204.placement_settle.bank import position

    captured=[]
    def finish(trace):
        captured.extend(placement_windows(trace,commands))
        return replay.ORIGINAL_PROGRESS(trace)
    with patch.object(sim,'Trace',replay.capture(sim.Trace,position,geometry)), patch.object(archived,'progress',finish):
        outcome=archived.replay(spec,paths,environment)
    return outcome,captured


def variant(spec, paths, episode, commands, windows, environment, geometry, width):
    import torch
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP,digest_array
    from v149_background_contact_replay import replay as sim
    from research_week_20261204.placement_settle.bank import position

    if not windows:
        return dict(episode,changed_commands=0,exact_reuse=True)
    seed=spec['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    state=official_state(spec)
    env=environment(bddl_file_name=spec['virtual_bddl'],has_renderer=False,has_offscreen_renderer=False,
                    use_camera_obs=False)
    try:
        assert env.noise==spec['expected_noise_code']
        env.noise=0
        env.seed(seed)
        env.reset()
        env.set_init_state(state)
        for _ in range(10):
            env.step(WARMUP)
        actual=env.get_sim_state()
        np.testing.assert_array_equal(actual,np.load(paths['initial'],allow_pickle=False))
        assert digest_array(actual)==read(Path(paths['receipt']))['first']['post_warmup_simulator_state_sha256']
        trace=replay.capture(sim.Trace,position,geometry)(env)
        trace.record(env,None)
        changed=[]
        targets={}
        for window in windows:
            for index in range(max(0,window['opening']-width),window['opening']):
                targets.setdefault(index,window)
        executed=[]
        for k, original in enumerate(commands):
            command=original.copy()
            window=targets.get(k)
            if window is not None and original[6]>0 and k>=2:
                _, subject, recipient=window['goal']
                body=trace.names.index(trace.subject_bodies[subject])
                if all(s[0] and s[1][body]==3 for s in trace.samples[-3:]):
                    from_relative=position(env,subject)-position(env,recipient)
                    opening=window['opening']
                    blend=np.array([ramp(k,opening,width),ramp(k,opening,width),ramp(k,opening,16)])
                    goal=window['anchor'][k]+blend*window['offset']
                    residual=goal-from_relative
                    if k<opening-16:
                        residual[2]=0.
                    delta=cap(.25*residual/.05,.25)
                    command[:3]=np.clip(command[:3]+delta,-1.,1.)
            assert np.array_equal(command[3:],original[3:])
            if not np.array_equal(command,original):
                changed.append(k)
            executed.append(command)
            _,_,done,_=env.step(command.tolist())
            trace.record(env,bool(command[6]>0))
            if done or env.check_success():
                break
        succeeded=bool(env.check_success())
        if not changed:
            assert len(executed)==len(commands) and succeeded==bool(episode['outcome'])
        summary=replay.analyse(trace,np.asarray(executed))
        return dict(summary,steps=len(executed),outcome=int(succeeded),changed_commands=len(changed),
                    first_changed=changed[0] if changed else None,exact_reuse=False,
                    matched_horizon_censored=not succeeded and len(executed)==len(commands) and len(commands)<520,
                    actions_sha256=hashlib.sha256(np.ascontiguousarray(executed).tobytes()).hexdigest())
    finally:
        env.close()


def run(shard,output):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    plan=read(PLAN)
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    source=read(canonical.PLAN)
    reference=read(RESULT)
    outcomes={(r['case'],r['order']):r['result']['outcome'] for r in reference['rows']}
    output.mkdir()
    prepare_simulator_logging(output)
    os.environ['LIBERO_CONFIG_PATH']=str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    with (output/'rows.jsonl').open('x') as stream:
        for cid in plan['cases'][shard::SHARDS]:
            record=source['order_three_case_records'][cid]
            spec=record['spec']
            geometry=source['train_geometry'][str(spec['task_index'])]
            reproduced={}
            for raw_order, entry in record['orders'].items():
                order=int(raw_order)
                actor=entry['router']
                key=tuple(actor['key'])
                if key not in reproduced:
                    commands=np.load(actor['actions'],allow_pickle=False)
                    original,windows=baseline(spec,actor,env_wrapper.ControlEnv,geometry,commands)
                    assert original['outcome']==outcomes[cid,order]
                    comparisons={name:variant(spec,actor,original,commands,windows,env_wrapper.ControlEnv,geometry,width)
                                 for name,width in WINDOWS.items()}
                    windows_log=[dict(goal=x['goal'],opening=x['opening'],offset=x['offset'].tolist()) for x in windows]
                    reproduced[key]=dict(original=original,compared=comparisons,eligible_windows=windows_log)
                row=dict(case=cid,category=spec['category'],order=order,source=actor['receipt'],**reproduced[key])
                stream.write(json.dumps(row,allow_nan=False)+'\n')
                stream.flush()
                print('Verified carry diagnostic',cid,'order',order,'windows',len(row['eligible_windows']),flush=True)


def report(root):
    from collections import Counter,defaultdict

    plan=read(PLAN)
    rows=[json.loads(l) for p in root.glob('shard_*/rows.jsonl') for l in p.read_text().splitlines()]
    assert len(rows)==len({(r['case'],r['order']) for r in rows})==42
    by_group=defaultdict(Counter)
    for r in rows:
        c=by_group[r['category']]
        c.update(conditions=1,original_successes=r['original']['outcome'],eligibility=int(bool(r['eligible_windows'])),
                 eligible_events=len(r['eligible_windows']))
        for name, outcome in r['compared'].items():
            base=r['original']['outcome']
            c.update({name+'_successes':outcome['outcome'],name+'_changes':int(outcome['changed_commands']>0),
                      name+'_gains':int(outcome['outcome']>base),name+'_losses':int(base>outcome['outcome']),
                      name+'_censored':int(outcome.get('matched_horizon_censored',False))})
    write(root/'verified.json',dict(plan=sha(PLAN),counts=by_group,rows=rows,new_policy_rollouts=0,
                                     plus_training_inputs=0,privileged_physics_counterfactual=True))
    print(dict(by_group),flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    cli.add_argument('out',type=Path,nargs='?')
    cli.add_argument('shard',type=int,nargs='?')
    args=cli.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='run':
        run(args.shard,args.out)
    else:
        report(args.out)
