"""Diagnose plate occlusion on the fixed clean validation observations."""

import os
from pathlib import Path
import sys

import h5py
import numpy as np
import mujoco

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.scene_visual.validate import RangeFile, labels
from .measure import HERE


def ray_observation(env,camera,body,xyz):
    model,data = env.sim.model,env.sim.data
    cam = model.camera_name2id(camera)
    origin = data.cam_xpos[cam].copy()
    rotation = data.cam_xmat[cam].reshape(3,3)
    option = mujoco.MjvOption()
    option.geomgroup[0] = env.env.render_collision_mesh
    option.geomgroup[1] = env.env.render_visual_mesh
    results = []
    for x,y in [(0,0),(.015,0),(-.015,0),(0,.015),(0,-.015)]:
        point = xyz+np.array([x,y,0.])
        direction = point-origin
        v = direction@rotation
        depth = -v[2]
        if depth<=0 or np.any(np.abs(v[:2])>=depth*np.tan(np.deg2rad(model.cam_fovy[cam]/2))):
            results.append(dict(status='outside_camera'))
            continue
        hit_id = np.array([-1],dtype=np.int32)
        ray = direction/np.linalg.norm(direction)
        distance = mujoco.mj_ray(model._model,data._data,origin,ray,option.geomgroup,True,-1,hit_id)
        geom = int(hit_id[0])
        if geom<0:
            results.append(dict(status='miss'))
            continue
        hit_body = int(model.geom_bodyid[geom])
        p = hit_body
        while p>0 and p!=body:
            p = int(model.body_parentid[p])
        results.append(dict(status='plate' if p==body else 'other',body=model.body_id2name(hit_body),
                            distance_cm=float(100*distance),target_cm=float(100*np.linalg.norm(direction))))
    return results


def run(registry,fit):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out = HERE/f'receiver_visibility_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    receipt,scope = read(registry/'verified.json'),read(fit/'verified.json')
    assert receipt['plus_inputs']==scope['plus_inputs']==0 and scope['plate_validation_episodes']==9
    manifest = {str(p):sha(p) for p in (registry/'verified.json',fit/'verified.json',Path(__file__))}
    result = []
    for t in (0,1):
        file = registry/f'task_{t}/registered.json'
        assert sha(file)==receipt['assets'][str(file)]
        rows = [r for r in read(file)['rows'] if r['split']=='validation' and r['goal'][2]=='plate_1']
        spec = labels.checked()['tasks'][str(t)]
        bank = {v['episode']:v for v in spec['records']}
        env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        env.seed(7)
        env.reset()
        try:
            with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
                for row in rows:
                    e = row['episode']
                    assert bank[e]['raw_demo']==row['raw_demo'] and bank[e]['split']=='validation'
                    g = db['data'][row['raw_demo']]
                    xml = g.attrs['model_file']
                    if isinstance(xml,bytes):
                        xml = xml.decode()
                    env.reset_from_xml_string(labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero'))
                    target = row['goal'][2]
                    body = env.env.obj_body_id[target]
                    states = []
                    for state in row['states']:
                        frame = state['frame']
                        env.set_init_state(g['states'][frame+1])
                        actual = position(env,target)
                        np.testing.assert_allclose(actual,state['receiver'],rtol=0,atol=1e-7)
                        states.append(dict(frame=frame,cameras={c:ray_observation(env,c,body,actual)
                                                                 for c in ('agentview','robot0_eye_in_hand')}))
                    result.append(dict(task=t,episode=e,states=states))
        finally:
            env.close()
    assert len({r['episode'] for r in result})==len(result)==9
    write(out/'verified.json',dict(rows=result,proofs=manifest,plus_inputs=0,new_policy_rollouts=0))


if __name__ == '__main__':
    run(*(Path(s).absolute() for s in sys.argv[1:]))
