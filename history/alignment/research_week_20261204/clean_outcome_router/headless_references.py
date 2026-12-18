"""Materialize exact archived controller fields without a live graphics context."""

from pathlib import Path
import os
import random
import sys

import h5py
import numpy as np

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from research_week_20261204.scene_visual.validate import RangeFile, labels, load
from .renderer import digest

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'donor_transfer_prior'


def main(task,out):
    os.environ['MUJOCO_GL']='disable'
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    from v308_clean_xml_fixture_registration.probe import relocated

    spec=labels.checked()['tasks'][str(task)]
    split,_=load(task)
    archive=(PRIOR/'train_7580293'/f'task_{task}/verified.json',PRIOR/'validation_7580294'/f'task_{task}/verified.json')
    assert sha(archive[0])==read(PRIOR/'weights_7580296.json')['sources'][str(archive[0])]
    assert sha(archive[1])==read(PRIOR/'clean_7580297/verified.json')['sources'][str(archive[1])]
    expected={q['episode']:q['init_sha256'] for path in archive for q in read(path)['rows']}
    assert set(expected)==set(split['train_ids']+split['val_ids'])
    rows={}
    with RangeFile(spec['url'],byte_limit=96*1024**2) as stream,h5py.File(stream,'r') as db:
        for rec in spec['records']:
            e=rec['episode']
            if e not in expected:
                continue
            g=db['data'][rec['raw_demo']]
            xml=g.attrs['model_file']
            xml=relocated(xml.decode() if isinstance(xml,bytes) else xml,labels.probe.mine.VENDOR/'libero/libero')
            s0,s1=g['states'][:2]
            random.seed(7)
            np.random.seed(7)
            env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(7)
                env.reset()
                env.reset_from_xml_string(xml)
                env.set_init_state(s0)
                env.step(g['actions'][0].tolist())
                obs=env.set_init_state(s1)
                robot=env.robots[0]
                robot.controller.update(force=True)
                d=env.sim.data
                wrist=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
                values=(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,wrist,robot.controller.goal_pos,
                        robot.controller.goal_ori,robot.gripper.current_action)
                assert list(map(digest,values))==expected[e],(task,e,'headless reference mismatch')
                rows[str(e)]=dict(digests=expected[e],ctrl=d.ctrl.tolist(),qacc=d.qacc_warmstart.tolist())
            finally:
                env.close()
    assert set(map(int,rows))==set(expected)
    write(out/f'task_{task}.json',dict(task=task,rows=rows,archives={str(p):sha(p) for p in archive},code=sha(Path(__file__))))
    print(task,len(rows),flush=True)


if __name__=='__main__':
    main(int(sys.argv[1]),Path(sys.argv[2]).absolute())
