"""Extract train-only physically aligned late transport labels."""
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_visual.validate import RangeFile, labels, Trace, prepare_simulator_logging
from research_week_20261204.grasp_handoff.model import read, sha
from .bank import position

HERE=Path(__file__).resolve().parent


def run(task,out,bank):
    folder=out/f'task_{task}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    proof=read(bank/'verified.json')
    file=bank/f'task_{task}/targets.json'
    assert sha(file)==proof['sources'][str(file)]
    original=read(file)
    schedule={}
    for r in original['rows']:
        e=r['episode']
        assert e in original['train_ids']
        schedule.setdefault(e,[]).append(r)
    spec=labels.checked()['tasks'][str(task)]
    source={v['episode']:v for v in spec['records']}
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset()
    rows=[]
    missing=dict(pose=0,contact=0,before_start=0)
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for e,events in sorted(schedule.items()):
                r=source[e]
                assert r['split']=='train'
                g=db['data'][r['raw_demo']]
                xml=g.attrs['model_file']
                if isinstance(xml,bytes):
                    xml=xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve()))
                sensor=Trace(env)
                for ev in events:
                    _,subject,destination=ev['goal']
                    addr=sensor.names.index(sensor.subject_bodies[subject])
                    for lead in (16,8,0):
                        frame=ev['phase']-lead
                        if frame<0:
                            missing['before_start']+=1
                            continue
                        obs=env.set_init_state(g['states'][frame+1])
                        hand=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                                   obs['robot0_gripper_qpos']]
                        filepose=np.r_[g['obs/ee_states'][frame],g['obs/gripper_states'][frame]]
                        if not labels.qualified(hand,filepose,spec['limits']):
                            missing['pose']+=1
                            continue
                        sensor.samples.clear()
                        sensor.record(env,None)
                        if sensor.samples[-1][1][addr]!=3:
                            missing['contact']+=1
                            continue
                        x=position(env,subject)
                        y=position(env,destination)
                        if lead==0:
                            np.testing.assert_array_equal(x-y,ev['target_xyz'])
                        local=Rotation.from_rotvec(hand[3:6]).inv().apply(x-hand[:3])
                        rows.append(dict(task=task,episode=e,source_raw=r['raw_demo'],goal=ev['goal'],
                                         phase=ev['phase'],frame=frame,lead=lead,hand=hand.tolist(),
                                         xyz=x.tolist(),receiver=y.tolist(),local=local.tolist()))
    finally:
        env.close()
    (folder/'labels.json').write_text(json.dumps(dict(rows=rows,missing=missing,trained_ids=original['train_ids']))+'\n')
    print('checked original late transport samples',task,len(rows),missing,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
