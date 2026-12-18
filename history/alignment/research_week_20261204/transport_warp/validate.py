"""Replay the fixed independent demonstration starts with phase-local control."""

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load, prepare_simulator_logging
from research_week_20261204.placement_settle.bank import position
from .control import ARMS, HERE, W, load_annotations, offset_profile, packet

BASE = W/'scene_visual/stable_7558264'
VISION = W/'scene_visual/GPU_7557977'


def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def replay(env, obs, wrist, donor, shift, extra, arm, events):
    trace = Trace(env)
    by_start = {e['opening']:e for e in events}
    by_end = {e['opening']+16:e for e in events}
    releases = {}
    actions = []
    for k in range(0,len(donor['cmd']),8):
        values = packet(donor,shift,extra,wrist(obs),k,arm)
        values[:,6] = np.where(values[:,6]<.5,1,-1)
        np.testing.assert_array_equal(values[:,6],donor['cmd'][k:k+len(values),6])
        stopped = False
        for j, action in enumerate(values):
            step = k+j
            if step in by_start:
                event = by_start[step]
                hold = trace.names.index(trace.subject_bodies[event['goal'][1]])
                trace.samples.clear()
                trace.record(env,None)
                xyz = position(env,event['goal'][1])-position(env,event['goal'][2])
                releases[step] = dict(goal=event['goal'],held=bool(trace.samples[-1][1][hold]==3),
                                      relative_cm=(100*xyz).tolist(),placed_after16=None)
            if step in by_end:
                event = by_end[step]
                releases[event['opening']]['placed_after16'] = bool(env.env._eval_predicate(event['goal']))
            actions.append(action.copy())
            obs,_,done,_ = env.step(action.tolist())
            stopped = bool(done or env.check_success())
            if stopped:
                break
        if stopped:
            break
    status = bool(env.check_success())
    missing = [g for g in trace.goals if not env.env._eval_predicate(g)]
    assert status == (not missing)
    return np.stack(actions),int(status),missing,releases


def main(task,out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    folder = out/f'task_{task}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def wrist(observation):
        return np.r_[observation['robot0_eef_pos'],quat2axisangle(observation['robot0_eef_quat'].copy()),
                     observation['robot0_gripper_qpos']]

    spec = labels.checked()['tasks'][str(task)]
    spec_rows = {r['episode']:r for r in spec['records']}
    split, library = load(task)
    annotations, proof = load_annotations(task)
    assert set(annotations).issubset(split['train_ids']) and not set(annotations)&set(split['val_ids'])
    ref_path = BASE/f'task_{task}/reset.jsonl'
    refs = {r['episode']:r for line in ref_path.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
    assert set(refs)==set(split['val_ids'])
    prediction = VISION/'validation_predictions.json'
    assert sha(prediction)==read(VISION/'verified.json')['assets'][str(prediction)]
    all_points = read(prediction)
    rows, redo, emitted = [], [], {}
    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream, h5py.File(stream,'r') as db:
        for i, e in enumerate(split['val_ids']):
            old = refs[e]
            assert all_points[str(e)]['task']==task and spec_rows[e]['split']=='validation'
            points = np.array(all_points[str(e)]['dino'])
            entry = db['data'][spec_rows[e]['raw_demo']]
            xml = entry.attrs['model_file']
            if isinstance(xml,bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero')
            state0,state1 = entry['states'][:2]
            first_action = entry['actions'][0]
            donor = next(b for b in library if b['e']==old['source'])
            windows = annotations.get(donor['e'],[])
            tested = ['base'] if i==0 or windows else []
            if windows:
                tested.extend(ARMS[1:])
            baseline_actions = None
            results = {}
            for arm in tested:
                random.seed(7)
                np.random.seed(7)
                env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(state0)
                    env.step(first_action.tolist())
                    obs = env.set_init_state(state1)
                    start = wrist(obs)
                    robot = env.robots[0]
                    robot.controller.update(force=True)
                    data = env.sim.data
                    hashes = list(map(digest,(env.sim.get_state().flatten(),data.ctrl,data.qacc_warmstart,start,
                                              robot.controller.goal_pos,robot.controller.goal_ori,
                                              robot.gripper.current_action)))
                    assert hashes==old['start_hashes'], (task,e,arm,hashes,old['start_hashes'])
                    assert choose(library,start,points)['e']==donor['e']
                    path = donor['pose'][:,:3]
                    shift = displacement(path,np.vstack([path[0],donor['points']]),np.vstack([start[:3],points]))
                    extra, used = offset_profile(donor,shift,points,windows)
                    if arm!='base' and not used:
                        continue
                    actions,success,missing,releases = replay(env,obs,wrist,donor,shift,extra,arm,used)
                finally:
                    env.close()
                tag = f'{e}/{arm}'
                emitted[tag] = actions
                change = {}
                if arm=='base':
                    assert digest(actions)==old['commands'] and success==old['success'] and len(actions)==old['executed']
                    baseline_actions = actions
                    redo.append(e)
                else:
                    limit = min(len(actions),len(baseline_actions))
                    delta = actions[:limit]-baseline_actions[:limit]
                    hit = np.flatnonzero(np.any(delta!=0,axis=1))
                    first = int(hit[0]) if len(hit) else None
                    start_allowed = used[0]['begin']+(8 if arm=='receiver_feedback' else 0)
                    if first is None:
                        assert len(actions)==len(baseline_actions) and success==old['success']
                    else:
                        assert first>=start_allowed and np.any(delta[first,:2]!=0) and np.all(delta[first,2:]==0)
                    change = dict(first=first,mean_absolute_xy=float(np.abs(delta[:,:2]).mean()))
                results[arm] = dict(reused=False,task=task,episode=e,source=donor['e'],arm=arm,success=success,
                                    steps=len(actions),sha=digest(actions),missing=missing,releases=releases,
                                    windows=used,finished_limit=len(donor['cmd']),difference=change)
            for arm in ARMS:
                if arm not in results:
                    results[arm] = dict(reused=True,task=task,episode=e,source=donor['e'],arm=arm,
                                        success=old['success'],steps=old['executed'],sha=old['commands'],
                                        finished_limit=len(donor['cmd']),windows=[])
                rows.append(results[arm])
            print(task,e,{a:results[a]['success'] for a in ARMS},flush=True)
    assert len(rows)==3*len(refs) and redo
    trace = folder/'actions.npz'
    np.savez_compressed(trace,**emitted)
    write(folder/'verified.json',dict(rows=rows,baseline_rechecks=redo,actions={str(trace):sha(trace)},
                                    sources={**proof, str(prediction):sha(prediction),str(ref_path):sha(ref_path)},
                                    protocol=sha(HERE/'protocol.md'),controller=sha(HERE/'control.py')))


def summarize(out):
    rows,trace,checks = [],{},0
    for t in range(10):
        doc = read(out/f'task_{t}/verified.json')
        assert doc['protocol']==sha(HERE/'protocol.md') and doc['controller']==sha(HERE/'control.py')
        assert all(sha(Path(p))==h for p,h in doc['actions'].items())
        rows.extend(doc['rows'])
        trace.update(doc['actions'])
        checks+=len(doc['baseline_rechecks'])
    assert len(rows)==210 and checks>=10
    scores = {a:sum(r['success'] for r in rows if r['arm']==a) for a in ARMS}
    assert scores['base']==53
    compare = {}
    for arm, base in ((ARMS[1],ARMS[0]),(ARMS[2],ARMS[0]),(ARMS[2],ARMS[1])):
        vals = {r['episode']:r['success'] for r in rows if r['arm']==arm}
        ctrl = {r['episode']:r['success'] for r in rows if r['arm']==base}
        assert len(vals)==len(ctrl)==70 and vals.keys()==ctrl.keys()
        compare[arm+'_vs_'+base] = dict(wins=[e for e,v in vals.items() if v>ctrl[e]],
                                       losses=[e for e,v in vals.items() if v<ctrl[e]])
    gates = {a:(scores[a]>=scores['base']+3 and len(compare[a+'_vs_base']['losses'])<=2) for a in ARMS[1:]}
    target = out/'cases.csv'
    with target.open('w',newline='') as f:
        columns = ('task','episode','source','arm','success','steps','reused')
        writer = csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    write(out/'verified.json',dict(scores=scores,comparisons=compare,eligible= gates, rows=rows,
                                   baseline_rechecks=checks,plus_training_inputs=0,assets=trace,
                                   csv=sha(target),clean_protocol=sha(HERE/'protocol.md')))
    print(scores,compare,gates,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='summary':
        summarize(Path(sys.argv[2]).absolute())
    else:
        main(int(sys.argv[1]),Path(sys.argv[2]).absolute())
