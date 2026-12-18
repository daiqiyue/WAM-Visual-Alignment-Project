"""Distinguish missed acquisition from loss during transport on frozen clean actions."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import opening, read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.placement_settle.packet_clean import signature
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels
from .carry_receiver_clean import PREVIOUS
from .measure import HERE, W, make_pose


def main(carry):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out = HERE/f'carry_grasp_replay_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    lock = carry/'verified.json'
    data = read(lock)
    assert all(sha(Path(p))==h for p,h in data['assets'].items())
    rim = [r for r in data['rows'] if r['arm']=='rim_carry' and r['events']]
    negative = [r for r in rim if not r['success'] and not r['events'][0]['held_at_opening']]
    positive = [r for r in rim if r['episode'] in data['gains']['rim_carry']]
    assert len(negative)==3 and len(positive)==1
    results = []
    source = {str(p):sha(p) for p in (lock,PREVIOUS/'verified.json',Path(__file__))}
    for t in sorted({r['task'] for r in negative+positive}):
        prior = PREVIOUS/f'task_{t}/verified.json'
        base = prior.with_name('actions.npz')
        before = read(prior)
        assert sha(base)==before['paths']
        begin = {r['episode']:r for r in before['rows'] if r['arm']=='base'}
        current = carry/f'task_{t}/actions.npz'
        proof = carry/f'task_{t}/verified.json'
        assert sha(current)==read(proof)['actions']
        stable = W/'scene_visual/stable_7558264'/f'task_{t}/reset.jsonl'
        starts = {r['episode']:r for line in stable.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
        source.update({str(p):sha(p) for p in (prior,base,proof,current,stable)})
        spec = labels.checked()['tasks'][str(t)]
        refs = {r['episode']:r for r in spec['records']}
        with np.load(base) as baseline, np.load(current) as revised, RangeFile(spec['url'],byte_limit=384*1024**2) as file,h5py.File(file,'r') as db:
            for row in negative+positive:
                if row['task']!=t:
                    continue
                e = row['episode']
                record = refs[e]
                assert record['split']=='validation' and e==begin[e]['episode']
                g = db['data'][record['raw_demo']]
                first,second = g['states'][:2]
                warm = g['actions'][0]
                xml = g.attrs['model_file']
                if isinstance(xml,bytes):
                    xml = xml.decode()
                xml = labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero')
                k = row['events'][0]['opening']
                for arm,actions,outcome in [('base',baseline[f'{e}/base'],begin[e]),('rim_carry',revised[f'{e}/rim_carry'],row)]:
                    assert signature(actions)==(outcome['commands'] if arm=='base' else outcome['actions'])
                    assert actions[k,6]<0
                    random.seed(7)
                    np.random.seed(7)
                    env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                    try:
                        env.seed(7)
                        env.reset()
                        env.reset_from_xml_string(xml)
                        env.set_init_state(first)
                        env.step(warm.tolist())
                        obs = env.set_init_state(second)
                        robot = env.robots[0]
                        robot.controller.update(force=True)
                        d = env.sim.data
                        start = make_pose(obs)
                        hashes = list(map(signature,(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,start,
                                                     robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                        assert hashes==starts[e]['start_hashes']
                        trace = Trace(env)
                        target = 'porcelain_mug_1'
                        index = trace.names.index(trace.subject_bodies[target])
                        samples = []
                        for step in range(len(actions)+1):
                            if step<=k:
                                trace.samples.clear()
                                trace.record(env,None)
                                touch = trace.samples[-1][1][index]==3
                                mug = position(env,target)
                                samples.append(dict(step=step,bilateral_closed=bool(touch and step>0 and actions[step-1,6]>0),
                                                    aperture_m=opening(make_pose(obs)),object=mug.tolist(),
                                                    relative_cm=(100*(mug-position(env,'plate_1'))).tolist()))
                            if step<len(actions):
                                obs,_,done,_ = env.step(actions[step].tolist())
                                if step<len(actions)-1:
                                    assert not done and not env.check_success()
                        assert int(env.check_success())==outcome['success']
                    finally:
                        env.close()
                    mask = np.array([s['bilateral_closed'] for s in samples],dtype=int)
                    acquired = np.flatnonzero(np.convolve(mask,np.ones(3,dtype=int),'valid')==3)
                    first_stable = int(acquired[0]) if len(acquired) else None
                    last = int(np.flatnonzero(mask)[-1]) if mask.any() else None
                    positions = np.array([s['object'] for s in samples])
                    moved = float(100*np.linalg.norm(positions-positions[0],axis=1).max())
                    result = dict(episode=e,task=t,arm=arm,success=outcome['success'],opening=k,first_stable=first_stable,
                                  last_bilateral=last,ever_moved_cm=moved,held_at_open=bool(mask[-1]),samples=samples)
                    results.append(result)
                    print(e,arm,'first/last/open',first_stable,last,k,'moved cm',round(moved,2),flush=True)
    assert len(results)==8
    write(out/'verified.json',dict(rows=results,proof=source,new_policy_rollouts=0,plus_inputs=0))


if __name__ == '__main__':
    main(Path(sys.argv[1]).absolute())
