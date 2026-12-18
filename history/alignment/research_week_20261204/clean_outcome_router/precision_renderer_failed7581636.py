"""Restore two verified simulator-internal vectors when hashes require it."""

import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

from .renderer import digest

REPAIR_FIELDS={1:'actuator_control',2:'qacc_warmstart'}


def restore_internal(values, reference, expected):
    original=list(map(digest,values))
    target=list(map(digest,reference))
    assert target==expected
    diffs={n:0. for n in REPAIR_FIELDS.values()}
    changed=[i for i,(a,b) in enumerate(zip(original,expected,strict=True)) if a!=b]
    assert set(changed).issubset(REPAIR_FIELDS),changed
    for i in changed:
        delta=float(abs(reference[i]-values[i]).max())
        assert delta<1.e-10
        diffs[REPAIR_FIELDS[i]]=delta
        np.copyto(values[i],reference[i])
    assert list(map(digest,values))==expected
    return diffs


def serve(pipe,root,vendor,config):
    try:
        from bind_egl_cuda import bind_egl_to_current_cuda
        bind_egl_to_current_cuda(Path(root)/'binding')
        os.environ['LIBERO_CONFIG_PATH']=config
        sys.path.insert(0,vendor)
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.transform_utils import quat2axisangle
        from v308_clean_xml_fixture_registration.probe import relocated

        def pose(obs):
            return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

        def fields(env,obs):
            d=env.sim.data
            robot=env.robots[0]
            return (env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,pose(obs),robot.controller.goal_pos,
                    robot.controller.goal_ori,robot.gripper.current_action)

        def restore(bddl,xml,s0,s1,warm,camera):
            random.seed(7)
            np.random.seed(7)
            env=ControlEnv(bddl,has_renderer=False,has_offscreen_renderer=camera,use_camera_obs=camera,
                           camera_heights=256,camera_widths=256)
            try:
                env.seed(7)
                env.reset()
                env.reset_from_xml_string(xml)
                env.set_init_state(s0)
                env.step(warm.tolist())
                obs=env.set_init_state(s1)
                env.robots[0].controller.update(force=True)
            except BaseException:
                env.close()
                raise
            return env,obs

        pipe.send(('ready',))
        while True:
            msg=pipe.recv()
            if msg[0]=='stop':
                return
            kind,entry,expected=msg
            assert kind=='trial'
            bddl,xml,s0,s1,warm=entry
            spec=bddl,relocated(xml,Path(vendor)/'libero/libero'),s0,s1,warm
            t0=time.monotonic()
            env,obs=restore(*spec,True)
            try:
                values=fields(env,obs)
                actual=list(map(digest,values))
                repair={k:0. for k in REPAIR_FIELDS.values()}
                if actual!=expected:
                    rng=(random.getstate(),np.random.get_state())
                    try:
                        twin,ref_obs=restore(*spec,False)
                        try:
                            repair=restore_internal(values,fields(twin,ref_obs),expected)
                        finally:
                            twin.close()
                    finally:
                        random.setstate(rng[0])
                        np.random.set_state(rng[1])
                actual=list(map(digest,fields(env,obs)))
                assert actual==expected
                pipe.send(('start',actual,repair))
                actions=[]
                for k in range(0,520,8):
                    frames=[np.ascontiguousarray(obs[n][::-1,::-1]) for n in ('agentview_image','robot0_eye_in_hand_image')]
                    pipe.send(('observe',(*frames,pose(obs).astype(np.float32))))
                    response=pipe.recv()
                    if response[0]=='stop':
                        return
                    kind,packet=response
                    assert kind=='packet' and packet.shape==(8,7) and np.isfinite(packet).all()
                    for row in packet:
                        v=row.copy()
                        v[6]=1. if row[6]<.5 else -1.
                        obs,_,done,_=env.step(v.tolist())
                        actions.append(v)
                        success=bool(env.check_success())
                        if done or success:
                            break
                    if done or success:
                        break
            finally:
                env.close()
            assert k//8+1==(len(actions)+7)//8 and (done or success or len(actions)==520)
            pipe.send(('result',dict(success=int(success),steps=len(actions),chunks=k//8+1,
                                     actions=digest(np.stack(actions)),elapsed=time.monotonic()-t0)))
    except (BrokenPipeError,EOFError):
        return
    except BaseException:
        try:
            pipe.send(('error',traceback.format_exc()))
        except (BrokenPipeError,EOFError):
            pass
    finally:
        pipe.close()
