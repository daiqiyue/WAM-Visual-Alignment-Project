"""Inhibit feedforward descent while the estimated horizontal error exceeds the frozen threshold."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.packet_clean import signature
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load
from research_week_20261204.placement_settle.bank import position
from .carry_contact_replay import contact_names
from .carry_receiver_clean import ARTIFACT, grasp_indices
from .carry_receiver_clock import carry_profiles
from .early_receiver import TASKS
from .early_receiver_clean import possible_windows
from .measure import HERE, W, make_pose

CARRY = HERE/'carry_clean_7577809'
GOAL = ['on','porcelain_mug_1','plate_1']


def clearance_reference(t):
    bank = W/'placement_settle'
    center = bank/'bank_7574216/medians.json'
    assert sha(center)==read(center.parent/'verified.json')['medians']
    labels_path = bank/f'late_labels_7574534/task_{t}/labels.json'
    assert sha(labels_path)==read(labels_path.parents[1]/'verified.json')['assets'][str(labels_path)]
    origin = np.array(read(center)[str(t)]['/'.join(GOAL)]['median_xyz'])
    rows = [r for r in read(labels_path)['rows'] if r['goal']==GOAL]
    delta = lambda r:np.array(r['xyz'])-r['receiver']
    final = np.stack([delta(r) for r in rows if r['lead']==0])
    prior = np.stack([delta(r) for r in rows if r['lead']==16])
    return dict(horizontal_m=float(np.quantile(np.linalg.norm(final[:,:2]-origin[:2],axis=1),.9)),
                clearance_m=float(np.median(prior[:,2])),target=origin.tolist(),n_final=len(final),n_clearance=len(prior),
                proof={str(p):sha(p) for p in (center,labels_path)})


def guarded_reference(reference,donor,pose,k,window,receiver,recipe):
    release,event = window
    last = release//8*8
    if not last-16<=k<=last:
        return None
    offset = Rotation.from_rotvec(pose[3:6]).apply(event['object_in_hand'])
    xy = np.linalg.norm((pose[:3]+offset-receiver-event['object_to_plate'])[:2])
    floor = receiver[2]+recipe['clearance_m']-offset[2]-donor['pose'][k,2]
    dz = float(np.clip(floor-reference[k,2],0.,.05)) if xy>recipe['horizontal_m'] else 0.
    return dict(step=k,estimated_error_cm=float(100*xy),delta_z_m=dz)


def execute(env,obs,donor,reference,window,receiver,recipe):
    actions,adjustments,contacts = [],[],[]
    release,_ = window
    track = Trace(env)
    mug = track.names.index(track.subject_bodies['porcelain_mug_1'])
    at_open = None
    terminal = False
    for k in range(0,min(len(donor['cmd']),520),8):
        hand = make_pose(obs)
        change = guarded_reference(reference,donor,hand,k,window,receiver,recipe)
        modified = reference
        if change is not None:
            adjustments.append(change)
            if change['delta_z_m']>0:
                modified = reference.copy()
                modified[k,2]+=change['delta_z_m']
        packet = commands(donor,modified,hand,k)
        if change is not None:
            prevent_descent = change['estimated_error_cm'] > 100*recipe['horizontal_m']
            change['downward_clamped'] = int((packet[:,2]<0).sum()) if prevent_descent else 0
            if prevent_descent:
                packet[:,2] = np.maximum(packet[:,2],0.)
        packet[:,6] = np.where(packet[:,6]<.5,1,-1)
        for j,v in enumerate(packet[:520-k]):
            step = k+j
            if release-16<=step<=release:
                _,hit = contact_names(env)
                if hit:
                    contacts.append(step)
            if step==release:
                assert v[6]<0
                track.samples.clear()
                track.record(env,None)
                at_open = dict(held=bool(track.samples[-1][1][mug]==3),
                               relative_cm=(100*(position(env,'porcelain_mug_1')-position(env,'plate_1'))).tolist())
            actions.append(v.copy())
            obs,_,done,_ = env.step(v.tolist())
            terminal = bool(done or env.check_success())
            if terminal:
                break
        if terminal:
            break
    goals = {'/'.join(g):bool(env.env._eval_predicate(g)) for g in track.goals}
    return np.stack(actions),int(env.check_success()),goals,adjustments,contacts,at_open


def run(t,out):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and t in TASKS
    dest = out/f'task_{t}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    receipt = CARRY/'verified.json'
    carry_proof = read(receipt)
    rows = {r['episode']:r for r in carry_proof['rows'] if r['task']==t and r['arm']=='rim_carry'}
    old_actions = CARRY/f'task_{t}/actions.npz'
    assert sha(old_actions)==carry_proof['assets'][str(old_actions)]
    recipe = clearance_reference(t)
    donor_windows,grasp_source = grasp_indices(t,possible_windows(t))
    fit = ARTIFACT/'predictions.json'
    assert sha(fit)==read(ARTIFACT/'verified.json')['evidence'][str(fit)]
    receivers = read(fit)
    frozen = W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(frozen)==read(frozen.parent/'verified.json')['assets'][str(frozen)]
    geometry = read(frozen)
    stable = W/'scene_visual/stable_7558264'/f'task_{t}/reset.jsonl'
    starts = {r['episode']:r for line in stable.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
    split,library = load(t)
    spec = labels.checked()['tasks'][str(t)]
    refs = {r['episode']:r for r in spec['records']}
    proof = {str(p):sha(p) for p in (receipt,old_actions,fit,frozen,stable,grasp_source,Path(__file__),HERE/'packet_descent_protocol.md',HERE/'descent_guard_clean.py')}
    result,trace = [],{}
    with np.load(old_actions) as archived, RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for e in split['val_ids']:
            assert refs[e]['split']=='validation'
            base = rows[e]
            windows = donor_windows.get(base['source'],{})
            if not windows:
                result.append(dict(episode=e,success=base['success'],base=base['success'],goals=base['goals'],reused=True))
                continue
            window, = windows.items()
            g = db['data'][refs[e]['raw_demo']]
            first,second = g['states'][:2]
            xml = g.attrs['model_file']
            if isinstance(xml,bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero')
            layout = np.array(geometry[str(e)]['dino'])
            receiver = np.array(receivers[str(e)]['plate_1'])
            original = archived[f'{e}/rim_carry']
            assert signature(original)==base['actions']
            random.seed(7)
            np.random.seed(7)
            env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(7)
                env.reset()
                env.reset_from_xml_string(xml)
                env.set_init_state(first)
                env.step(g['actions'][0].tolist())
                obs = env.set_init_state(second)
                robot = env.robots[0]
                robot.controller.update(force=True)
                d = env.sim.data
                start = make_pose(obs)
                actual = list(map(signature,(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,start,
                                             robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                assert actual==starts[e]['start_hashes']
                donor = choose(library,start,layout)
                assert donor['e']==base['source']
                ref = donor['pose'][:,:3]
                shift = displacement(ref,np.vstack([ref[0],donor['points']]),np.vstack([start[:3],layout]))
                revised,_ = carry_profiles(donor,shift,windows,receiver)
                actions,success,goals,adjust,contacts,opening = execute(env,obs,donor,revised,window,receiver,recipe)
            finally:
                env.close()
            change = [r['step'] for r in adjust if r['delta_z_m']>0 or r['downward_clamped']>0]
            if change:
                n = change[0]
                np.testing.assert_array_equal(actions[:n],original[:n])
                limit = min(len(actions),len(original))
                differences = np.flatnonzero(np.any(actions[:limit]!=original[:limit],axis=1))
                if len(differences):
                    d = int(differences[0])
                    end = min(d+8,limit)
                    assert d in change and actions[d,2]!=original[d,2]
                    same_dims = [0,1,3,4,5,6]
                    np.testing.assert_array_equal(actions[d:end][:,same_dims],original[d:end][:,same_dims])
                else:
                    np.testing.assert_array_equal(actions,original)
                    assert success==base['success']
            else:
                np.testing.assert_array_equal(actions,original)
                assert success==base['success']
            result.append(dict(episode=e,success=success,base=base['success'],goals=goals,reused=False,
                               contacts=contacts,adjustments=adjust,opening=opening,actions=signature(actions)))
            trace[str(e)] = actions
            print(t,e,success,change,contacts,opening,flush=True)
    assert len(result)==len(split['val_ids'])
    trace_file = dest/'actions.npz'
    np.savez_compressed(trace_file,**trace)
    write(dest/'verified.json',dict(rows=result,recipe=recipe,proof=proof,actions=sha(trace_file)))


def seal(out):
    assets,rows = {},[]
    for t in TASKS:
        p = out/f'task_{t}/verified.json'
        d = read(p)
        f = p.with_name('actions.npz')
        assert sha(f)==d['actions']
        assets.update({str(p):sha(p),str(f):sha(f)})
        rows.extend(d['rows'])
    assert len(rows)==len({r['episode'] for r in rows})==14
    gains = [r['episode'] for r in rows if r['success']>r['base']]
    losses = [r['episode'] for r in rows if r['success']<r['base']]
    write(out/'verified.json',dict(rows=rows,base=sum(r['base'] for r in rows),guard=sum(r['success'] for r in rows),
                                   gains=gains,losses=losses,eligible_plus=len(gains)>len(losses) and len(losses)<=1,
                                   plus_training_inputs=0,assets=assets))
    print('gains',gains,'losses',losses,flush=True)


if __name__ == '__main__':
    out = Path(sys.argv[2]).absolute()
    if sys.argv[1]=='seal':
        seal(out)
    else:
        run(int(sys.argv[1]),out)
