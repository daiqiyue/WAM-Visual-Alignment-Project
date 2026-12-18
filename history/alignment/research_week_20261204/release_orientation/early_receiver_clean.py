"""Roll out the frozen early plate estimate across all compatible clean starts."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from v33.common import ROOT, sha, write
from simulator_logging import prepare_simulator_logging
from research_week_20261204.grasp_handoff.model import load_policy, read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.placement_settle.packet_clean import rollout, signature
from research_week_20261204.placement_settle.packet_control import SettleClock
from research_week_20261204.pre_release_geometry.control import load_events
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.validate import RangeFile, labels, load
from .early_receiver import TASKS
from .early_receiver_clock import ReceiverClock
from .measure import HERE, W, make_pose

ARMS = ('base','matched_hold','scene_receiver','mesh_receiver','true_receiver')


def possible_windows(task):
    bank = W/'placement_settle/bank_7574216'
    center = bank/'medians.json'
    assert sha(center)==read(bank/'verified.json')['medians']
    targets = read(center)[str(task)]
    path = W/f'grasp_offset_transfer/bank_7560799/task_{task}/records.json'
    assert sha(path)==read(path.parents[1]/'verified.json')['assets'][str(path)]
    offsets = read(path)['records']
    by_source = {}
    for e,events in load_events(task).items():
        by_source[int(e)] = {}
        for event in events:
            target = event['target']
            goal = '/'.join(event['goal'])
            if target!='plate_1' or not targets[goal]['supported']:
                continue
            k = event['release']-1
            locals_ = [x['local'] for x in offsets.get(e,[]) if x['end']==k and x['subject']==event['subject']]
            if len(locals_)==1:
                by_source[int(e)][k] = dict(name=target,object_in_hand=np.array(locals_[0]),
                                           object_to_plate=np.array(targets[goal]['median_xyz']),goal=event['goal'])
    return by_source


def run(t,out,artifact):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and t in TASKS
    folder = out/f'task_{t}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    fit = read(artifact/'verified.json')
    mesh_file = artifact/'predictions.json'
    assert sha(mesh_file)==fit['evidence'][str(mesh_file)] and fit['plus_inputs']==0
    projections = read(mesh_file)
    baseline_folder = W/'scene_visual/stable_7558264'
    original_predictions = W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(original_predictions)==read(original_predictions.parent/'verified.json')['assets'][str(original_predictions)]
    predictions = read(original_predictions)
    packet_root = W/'placement_settle/packet_CPU_7574519'
    previous = packet_root/f'task_{t}/trials.jsonl'
    prev_meta = read(packet_root/'verified.json')
    assert sha(previous)==prev_meta['sources'][str(previous.relative_to(ROOT))]
    reference = {r['episode']:r for l in previous.read_text().splitlines() if (r:=json.loads(l))['arm']=='base'}
    reset_file = baseline_folder/f'task_{t}/reset.jsonl'
    baseline = {r['episode']:r for line in reset_file.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
    split,library = load(t)
    index = split['names'].index('plate_1')
    windows = possible_windows(t)
    floor = load_policy()['floor']
    spec = labels.checked()['tasks'][str(t)]
    raw = {r['episode']:r for r in spec['records']}
    results,trace_arrays = [],{}
    manifest = {str(f):sha(f) for f in (mesh_file,artifact/'verified.json',original_predictions,previous,reset_file,Path(__file__),
                                        HERE/'early_receiver_clock.py',HERE/'early_receiver_protocol.md')}
    with RangeFile(spec['url'],byte_limit=384*1024**2) as file,h5py.File(file,'r') as db:
        for e in split['val_ids']:
            assert raw[e]['split']=='validation' and e not in windows and predictions[str(e)]['task']==t
            demo = db['data'][raw[e]['raw_demo']]
            state0,state1 = demo['states'][:2]
            warm = demo['actions'][0]
            layout = np.array(predictions[str(e)]['dino'])
            mesh = np.array(projections[str(e)]['plate_1'])
            xml = demo.attrs['model_file']
            if isinstance(xml,bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero')
            done_arms = {}
            enabled = None
            for arm in ARMS:
                if arm!='base' and not enabled:
                    row = dict(done_arms['base'],arm=arm,reused=True)
                    results.append(row)
                    continue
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
                    assert hashes==baseline[e]['start_hashes']
                    donor = choose(library,start,layout)
                    assert donor['e']==baseline[e]['source']==reference[e]['source']
                    ref = donor['pose'][:,:3]
                    shift = displacement(ref,np.vstack([ref[0],donor['points']]),np.vstack([start[:3],layout]))
                    enabled = windows.get(donor['e'],{})
                    if arm in ('base','matched_hold'):
                        clock = SettleClock(donor,shift,{k:x['name'] for k,x in enabled.items()},floor,
                                            'base' if arm=='base' else 'timed_packet')
                    else:
                        if arm=='true_receiver':
                            receiver = lambda name:position(env,name)
                        else:
                            frozen = layout[index] if arm=='scene_receiver' else mesh
                            receiver = lambda name:frozen
                        clock = ReceiverClock(donor,shift,enabled,floor,receiver)
                    result,actions = rollout(env,obs,make_pose,clock)
                    goals = {'/'.join(k):bool(env.env._eval_predicate(k)) for k in env.env.parsed_problem['goal_state']}
                finally:
                    env.close()
                if arm=='base':
                    assert all(result[k]==reference[e][k] for k in ('commands','executed','success'))
                    old_actions = actions
                elif result['holds']:
                    pre = result['holds'][0]['physical']
                    np.testing.assert_array_equal(actions[:pre],old_actions[:pre])
                else:
                    np.testing.assert_array_equal(actions,old_actions)
                for hold in result['holds']:
                    where = hold['physical']+16
                    hold['source_opening_executed'] = bool(where<len(actions) and actions[where,6]<0)
                row = dict(episode=e,task=t,arm=arm,source=donor['e'],goals=goals,reused=False,available=len(enabled),**result)
                done_arms[arm] = row
                trace_arrays[f'{e}/{arm}'] = actions
                results.append(row)
                print(t,e,arm,result['success'],len(result['holds']),flush=True)
    assert len(results)==5*len(split['val_ids'])
    paths = folder/'actions.npz'
    np.savez_compressed(paths,**trace_arrays)
    write(folder/'verified.json',dict(rows=results,paths=sha(paths),evidence=manifest))


def seal(out,artifact):
    tasks = {t:out/f'task_{t}/verified.json' for t in TASKS}
    merged = [r for p in tasks.values() for r in read(p)['rows']]
    scores = {k:sum(r['success'] for r in merged if r['arm']==k) for k in ARMS}
    by = {a:{r['episode']:r for r in merged if r['arm']==a} for a in ARMS}
    assert all(len(v)==14 and set(v)==set(by['base']) for v in by.values())
    gains = {a:sorted(e for e,r in by[a].items() if r['success']>by['base'][e]['success']) for a in ARMS}
    losses = {a:sorted(e for e,r in by[a].items() if r['success']<by['base'][e]['success']) for a in ARMS}
    eligible = read(artifact/'verified.json')['eligible'] and scores['mesh_receiver']>max(scores['base'],scores['matched_hold']) and len(losses['mesh_receiver'])<=1
    evidence = {str(p):sha(p) for p in tasks.values()}
    for p in tasks.values():
        assert sha(p.with_name('actions.npz'))==read(p)['paths']
        evidence[str(p.with_name('actions.npz'))] = read(p)['paths']
    write(out/'verified.json',dict(rows=merged,scores=scores,gains=gains,losses=losses,eligible_plus=eligible,
                                   clean_episodes=14,plus_inputs=0,plus_rollouts=0,assets=evidence))
    print(scores,gains,losses,eligible,flush=True)


if __name__ == '__main__':
    dest,fit = (Path(p).absolute() for p in sys.argv[2:])
    if sys.argv[1]=='seal':
        seal(dest,fit)
    else:
        run(int(sys.argv[1]),dest,fit)
