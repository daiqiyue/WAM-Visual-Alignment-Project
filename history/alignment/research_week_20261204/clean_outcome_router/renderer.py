"""Restore demonstration starts in a process with no inference model."""

import hashlib
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np


def digest(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def serve(pipe, root, vendor, config):
    try:
        from bind_egl_cuda import bind_egl_to_current_cuda

        bind_egl_to_current_cuda(Path(root)/'binding')
        os.environ['LIBERO_CONFIG_PATH'] = config
        sys.path.insert(0,vendor)
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.transform_utils import quat2axisangle
        from v308_clean_xml_fixture_registration.probe import relocated

        def pose(obs):
            return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

        def current(obs):
            rgb = [np.ascontiguousarray(obs[name][::-1,::-1]) for name in ('agentview_image','robot0_eye_in_hand_image')]
            return (*rgb,pose(obs).astype(np.float32))

        pipe.send(('ready',))
        while True:
            msg = pipe.recv()
            if msg[0]=='stop':
                return
            assert msg[0]=='trial'
            bddl,xml,state0,state1,warm = msg[1]
            xml = relocated(xml,Path(vendor)/'libero/libero')
            random.seed(7)
            np.random.seed(7)
            env = ControlEnv(bddl,has_renderer=False,has_offscreen_renderer=True,use_camera_obs=True,
                             camera_heights=256,camera_widths=256)
            before = time.monotonic()
            try:
                env.seed(7)
                env.reset()
                env.reset_from_xml_string(xml)
                env.set_init_state(state0)
                env.step(warm.tolist())
                obs = env.set_init_state(state1)
                robot = env.robots[0]
                robot.controller.update(force=True)
                d = env.sim.data
                sig = list(map(digest,(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,pose(obs),
                                       robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                pipe.send(('start',sig))
                actions, ended, chunks = [],False,0
                for _ in range(0,520,8):
                    pipe.send(('observe',current(obs)))
                    kind, packet = pipe.recv()
                    assert kind=='packet' and packet.shape==(8,7) and np.isfinite(packet).all()
                    chunks += 1
                    for row in packet:
                        value = row.copy()
                        value[6] = 1. if row[6]<.5 else -1.
                        obs,_,done,_ = env.step(value.tolist())
                        actions.append(value)
                        success = bool(env.check_success())
                        if done or success:
                            ended = True
                            break
                    if ended:
                        break
            finally:
                env.close()
            assert chunks==(len(actions)+7)//8 and (ended or len(actions)==520)
            pipe.send(('result',dict(success=int(success),steps=len(actions),chunks=chunks,
                                     actions=digest(np.stack(actions)),elapsed=time.monotonic()-before)))
    except (BrokenPipeError,EOFError):
        return
    except BaseException:
        pipe.send(('error',traceback.format_exc()))
    finally:
        pipe.close()
