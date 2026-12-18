"""Check the observation-only release settling policy on 70 clean starts."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.export import HERE as VISUAL
from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from research_week_20261204.pre_release_geometry.control import load_events
from research_week_20261204.grasp_handoff.model import load_policy, read, sha
from .packet_control import ARMS, SettleClock

HERE=Path(__file__).resolve().parent


def signature(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def rollout(env, obs, pose, clock):
    actions = []
    while len(actions)<520:
        p = clock.packet(pose(obs),len(actions))
        if p is None:
            break
        p = p.copy()
        p[:,6] = np.where(p[:,6]<.5,1,-1)
        terminal = False
        for value in p:
            actions.append(value.copy())
            obs,_,done,_=env.step(value.tolist())
            terminal=bool(done or env.check_success())
            if terminal or len(actions)==520:
                break
        if terminal:
            break
    assert len(actions)>0
    actions=np.stack(actions)
    return dict(executed=len(actions),success=int(env.check_success()),commands=signature(actions),
                checks=clock.checks,holds=clock.insertions),actions


def run(t,out,trained):
    lock=read(HERE/'packet_lock.json')
    assert all(sha(p)==h for p,h in lock.items())
    dest=out/f'task_{t}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    split, library = load(t)
    data=read(trained/'verified.json')
    assert sha(trained/'medians.json')==data['medians']
    target_bank=read(trained/'medians.json')[str(t)]
    win={int(e):{x['release']-1:x['subject'] for x in rows
          if target_bank['/'.join(x['goal'])]['supported']} for e,rows in load_events(t).items()}
    floor=load_policy()['floor']
    baseline = {r['episode']:r for line in (VISUAL/f'stable_7558264/task_{t}/reset.jsonl').read_text().splitlines()
                if (r:=json.loads(line))['arm']=='dino'}
    fp=VISUAL/'GPU_7557977/validation_predictions.json'
    assert sha(fp)==read(fp.parent/'verified.json')['assets'][str(fp)]
    predictions=read(fp)
    spec=labels.checked()['tasks'][str(t)]
    raw={q['episode']:q for q in spec['records']}
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for e in split['val_ids']:
            assert raw[e]['split']=='validation' and e not in win and predictions[str(e)]['task']==t
            demo=db['data'][raw[e]['raw_demo']]
            state0,state1=demo['states'][:2]
            warm=demo['actions'][0]
            xml=demo.attrs['model_file']
            if isinstance(xml,bytes):
                xml=xml.decode()
            xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
            final=baseline[e]
            points=np.asarray(predictions[str(e)]['dino'])
            for arm in ARMS:
                reuse = (arm=='aperture_packet' and not any(z['eligible_aperture'] for z in reference['checks'])) or (
                         arm=='timed_packet' and not reference['checks'])
                if reuse:
                    result=reference
                else:
                    random.seed(7)
                    np.random.seed(7)
                    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                    try:
                        env.seed(7)
                        env.reset()
                        env.reset_from_xml_string(xml)
                        env.set_init_state(state0)
                        env.step(warm.tolist())
                        obs=env.set_init_state(state1)
                        robot=env.robots[0]
                        robot.controller.update(force=True)
                        start=pose(obs)
                        d=env.sim.data
                        hashes=list(map(signature,(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,start,
                                     robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                        assert hashes==final['start_hashes'],(t,e,arm)
                        donor=choose(library,start,points)
                        assert donor['e']==final['source']
                        ref=donor['pose'][:,:3]
                        shift=displacement(ref,np.vstack([ref[0],donor['points']]),np.vstack([start[:3],points]))
                        clock=SettleClock(donor,shift,win.get(donor['e'],{}),floor,arm)
                        result,actions=rollout(env,obs,pose,clock)
                    finally:
                        env.close()
                    if arm=='base':
                        for k in ('commands','executed','success'):
                            assert result[k]==final[k],(t,e,k,result[k],final[k])
                        reference,old_actions=result,actions
                        event_count=len(win.get(donor['e'],{}))
                    elif result['holds']:
                        before=result['holds'][0]['physical']
                        assert before>0
                        np.testing.assert_array_equal(actions[:before],old_actions[:before])
                    else:
                        assert result['commands']==reference['commands']
                record=dict(task=t,episode=e,arm=arm,source=final['source'],initial=final['start_hashes'],
                            reused=bool(reuse),available_windows=event_count,**result)
                with (dest/'trials.jsonl').open('a') as f:
                    f.write(json.dumps(record)+'\n')
    print('verified placement packet clock',t,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
