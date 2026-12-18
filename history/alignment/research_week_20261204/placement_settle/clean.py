"""Run exact-start clean 3-D release diagnostics with two matched controls."""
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
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load, prepare_simulator_logging
from research_week_20261204.pre_release_geometry.control import load_events
from research_week_20261204.grasp_handoff.model import read, sha
from .control import rollout

HERE = Path(__file__).resolve().parent
ARMS=('base','nominal','oracle3d')


def signature(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def run(t,out,trained):
    manifest=read(HERE/'clean_lock.json')
    assert all(sha(p)==h for p,h in manifest.items())
    dest=out/f'task_{t}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    proof=read(trained/'verified.json')
    assert proof['protocol']==sha(HERE/'protocol.md') and proof['training_episodes']==308
    assert sha(trained/'medians.json')==proof['medians']
    targets=read(trained/'medians.json')[str(t)]
    split,library=load(t)
    registered=load_events(t)
    source=VISUAL/f'stable_7558264/task_{t}/reset.jsonl'
    baseline={r['episode']:r for line in source.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
    v=VISUAL/'GPU_7557977/validation_predictions.json'
    assert sha(v)==read(v.parent/'verified.json')['assets'][str(v)]
    predictions=read(v)
    spec=labels.checked()['tasks'][str(t)]
    raw={v['episode']:v for v in spec['records']}
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for e in split['val_ids']:
            assert raw[e]['split']=='validation' and predictions[str(e)]['task']==t
            demo=db['data'][raw[e]['raw_demo']]
            s0,s1=demo['states'][:2]
            warm=demo['actions'][0]
            xml=demo.attrs['model_file']
            if isinstance(xml,bytes):xml=xml.decode()
            xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
            gold=baseline[e]
            pts=np.asarray(predictions[str(e)]['dino'])
            for arm in ARMS:
                reused=arm!='base' and not reference['events']
                if reused:
                    result=reference
                else:
                    random.seed(7)
                    np.random.seed(7)
                    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                    try:
                        env.seed(7)
                        env.reset()
                        env.reset_from_xml_string(xml)
                        env.set_init_state(s0)
                        env.step(warm.tolist())
                        obs=env.set_init_state(s1)
                        robot=env.robots[0]
                        robot.controller.update(force=True)
                        hand=pose(obs)
                        d=env.sim.data
                        initial=list(map(signature,(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,hand,
                            robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                        assert initial==gold['start_hashes']
                        chosen=choose(library,hand,pts)
                        assert chosen['e']==gold['source']
                        h=chosen['pose'][:,:3]
                        warp=displacement(h,np.vstack([h[0],chosen['points']]),np.vstack([hand[:3],pts]))
                        a,ok,ev,goals=rollout(env,obs,pose,chosen,warp,registered.get(str(chosen['e']),[]),targets,Trace,arm)
                    finally:
                        env.close()
                    result=dict(success=ok,executed=len(a),commands=signature(a),events=ev,goals=goals)
                    if arm=='base':
                        assert all(result[k]==gold[k] for k in ('success','executed','commands')),(t,e)
                        reference,base_actions=result,a
                    else:
                        first=min(ev.values(),key=lambda x:x['physical_step'])
                        k=first['physical_step']
                        np.testing.assert_array_equal(a[:k],base_actions[:k])
                value=dict(task=t,episode=e,arm=arm,reused=reused,initial=gold['start_hashes'],
                           donor=gold['source'],**result)
                with (dest/'trials.jsonl').open('a') as f:
                    f.write(json.dumps(value)+'\n')
    print('verified XYZ settle across held-out starts',t,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
