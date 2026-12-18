"""Test transport-phase delivery on the frozen clean plate episodes."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.placement_settle.packet_clean import signature
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load
from .carry_receiver_clock import carry_profiles
from .early_receiver import TASKS
from .early_receiver_clean import possible_windows
from .measure import HERE, W, make_pose

ARMS = ('base','scene_carry','rim_carry','true_carry')
ARTIFACT = HERE/'early_receiver_7577091'
PREVIOUS = HERE/'early_clean_7577109'


def grasp_indices(t,by_source):
    source = W/f'grasp_offset_transfer/bank_7560799/task_{t}/records.json'
    assert sha(source)==read(source.parents[1]/'verified.json')['assets'][str(source)]
    earlier = read(source)['records']
    for e,windows in by_source.items():
        for k,event in windows.items():
            entry, = [r for r in earlier[str(e)] if r['end']==k and r['goal']==event['goal']]
            event['grasp'] = entry['start']
    return by_source,source


def simulate(env,obs,donor,shift,events):
    sentinel = Trace(env)
    subject = sentinel.names.index(sentinel.subject_bodies['porcelain_mug_1'])
    boundaries = {v['opening']:v for v in events}
    emitted = []
    for k in range(0,min(len(donor['cmd']),520),8):
        packet = commands(donor,shift,make_pose(obs),k)
        packet[:,6] = np.where(packet[:,6]<.5,1,-1)
        for j,a in enumerate(packet[:520-k]):
            step = k+j
            if step in boundaries:
                event = boundaries[step]
                assert a[6]<0
                sentinel.samples.clear()
                sentinel.record(env,None)
                event['held_at_opening'] = bool(sentinel.samples[-1][1][subject]==3)
                event['relative_at_opening_cm'] = (100*(position(env,'porcelain_mug_1')-position(env,'plate_1'))).tolist()
            emitted.append(a.copy())
            obs,_,done,_ = env.step(a.tolist())
            if done or env.check_success():
                break
        else:
            continue
        break
    goals = {'/'.join(g):bool(env.env._eval_predicate(g)) for g in sentinel.goals}
    return np.stack(emitted),int(env.check_success()),goals


def run(t,out):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and t in TASKS
    folder = out/f'task_{t}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    original = PREVIOUS/f'task_{t}/verified.json'
    archive = PREVIOUS/f'task_{t}/actions.npz'
    prior = read(original)
    assert sha(archive)==prior['paths'] and read(ARTIFACT/'verified.json')['eligible']
    baseline = {r['episode']:r for r in prior['rows'] if r['arm']=='base'}
    stable = W/'scene_visual/stable_7558264'/f'task_{t}/reset.jsonl'
    starts = {r['episode']:r for line in stable.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
    frozen_scene = W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(frozen_scene)==read(frozen_scene.parent/'verified.json')['assets'][str(frozen_scene)]
    geometry = read(frozen_scene)
    projection = ARTIFACT/'predictions.json'
    assert sha(projection)==read(ARTIFACT/'verified.json')['evidence'][str(projection)]
    rim = read(projection)
    split,library = load(t)
    index = split['names'].index('plate_1')
    windows,offsets = grasp_indices(t,possible_windows(t))
    spec = labels.checked()['tasks'][str(t)]
    raw = {r['episode']:r for r in spec['records']}
    results,trace = [],{}
    manifest = {str(p):sha(p) for p in (original,archive,stable,frozen_scene,projection,offsets,Path(__file__),
                                        HERE/'carry_receiver_clock.py',HERE/'carry_receiver_protocol.md')}
    with np.load(archive) as archived, RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for e in split['val_ids']:
            old = baseline[e]
            assert raw[e]['split']=='validation' and e not in windows
            selected = windows.get(old['source'],{})
            base_row = dict(episode=e,task=t,arm='base',success=old['success'],goals=old['goals'],source=old['source'],
                            steps=old['executed'],reused=True,events=[])
            results.append(base_row)
            if not selected:
                results.extend(dict(base_row,arm=a) for a in ARMS[1:])
                continue
            g = db['data'][raw[e]['raw_demo']]
            state0,state1 = g['states'][:2]
            warm = g['actions'][0]
            xml = g.attrs['model_file']
            if isinstance(xml,bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero')
            layout = np.asarray(geometry[str(e)]['dino'])
            for arm in ARMS[1:]:
                random.seed(7)
                np.random.seed(7)
                env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(state0)
                    env.step(warm.tolist())
                    obs = env.set_init_state(state1)
                    robot = env.robots[0]
                    robot.controller.update(force=True)
                    start = make_pose(obs)
                    d = env.sim.data
                    hashes = list(map(signature,(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,start,
                                                 robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                    assert hashes==starts[e]['start_hashes']
                    donor = choose(library,start,layout)
                    assert donor['e']==old['source']
                    ref = donor['pose'][:,:3]
                    shift = displacement(ref,np.vstack([ref[0],donor['points']]),np.vstack([start[:3],layout]))
                    receiver = layout[index] if arm=='scene_carry' else np.array(rim[str(e)]['plate_1'])
                    if arm=='true_carry':
                        receiver = position(env,'plate_1')
                    change,events = carry_profiles(donor,shift,selected,receiver)
                    actions,success,goals = simulate(env,obs,donor,change,events)
                finally:
                    env.close()
                base = archived[f'{e}/base']
                first = min(r['first_nonzero'] for r in events)
                n = min(first,len(base),len(actions))
                np.testing.assert_array_equal(actions[:n],base[:n])
                if n<first:
                    np.testing.assert_array_equal(actions,base)
                    assert success==old['success']
                results.append(dict(episode=e,task=t,arm=arm,success=success,goals=goals,source=donor['e'],steps=len(actions),
                                    reused=False,events=events,receiver=receiver.tolist(),actions=signature(actions)))
                trace[f'{e}/{arm}'] = actions
                print(t,e,arm,success,goals,flush=True)
    assert len(results)==len(split['val_ids'])*len(ARMS)
    paths = folder/'actions.npz'
    np.savez_compressed(paths,**trace)
    write(folder/'verified.json',dict(rows=results,actions=sha(paths),evidence=manifest))


def seal(out):
    assets = {}
    rows = []
    for t in TASKS:
        path = out/f'task_{t}/verified.json'
        d = read(path)
        actions = path.with_name('actions.npz')
        assert sha(actions)==d['actions']
        rows.extend(d['rows'])
        assets.update({str(path):sha(path),str(actions):d['actions']})
    by = {a:{r['episode']:r for r in rows if r['arm']==a} for a in ARMS}
    assert all(len(x)==14 and set(x)==set(by['base']) for x in by.values())
    scores = {a:sum(r['success'] for r in x.values()) for a,x in by.items()}
    primary = {a:sum(any(k.endswith('/plate_1') and s for k,s in r['goals'].items()) for r in x.values()) for a,x in by.items()}
    gains = {a:sorted(e for e,r in x.items() if r['success']>by['base'][e]['success']) for a,x in by.items()}
    losses = {a:sorted(e for e,r in x.items() if r['success']<by['base'][e]['success']) for a,x in by.items()}
    hold = read(PREVIOUS/'verified.json')['scores']['matched_hold']
    eligible = scores['rim_carry']>max(hold,scores['scene_carry']) and len(losses['rim_carry'])<=1
    write(out/'verified.json',dict(rows=rows,scores=scores,plate1_at_end=primary,gains=gains,losses=losses,
                                   plus_eligible=eligible,plus_inputs=0,physical_trials=sum(not r['reused'] for r in rows),assets=assets))
    print(scores,primary,gains,losses,eligible,flush=True)


if __name__=='__main__':
    output = Path(sys.argv[2]).absolute()
    if sys.argv[1]=='seal':
        seal(output)
    else:
        run(int(sys.argv[1]),output)
