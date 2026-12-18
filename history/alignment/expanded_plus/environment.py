"""The official Plus reset path shared by qualification and eventual policies."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from v33.common import digest, sha
from evaluation_exposure.heldout_candidates import state_rows
from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array

from .protocol import CONFIG, VENDOR


def hash_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def bind_renderer(out):
    from simulator_logging import prepare_simulator_logging
    from bind_egl_cuda import bind_egl_to_current_cuda

    prepare_simulator_logging(out)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    binding = bind_egl_to_current_cuda(out / 'binding')
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    return binding, env_wrapper.OffScreenRenderEnv


def official_state(case):
    state_path = Path(case['state_path'])
    bddl = Path(case['bddl'])
    assert sha(state_path) == case['state_file_sha256'] and sha(bddl) == case['bddl_sha256']
    row = state_rows(state_path, case.get('state_resolution') == 'variant_layout')[case['init_state_id']]
    assert digest(row.tolist()) == case['state_row_sha256']
    values = np.array(row, dtype=np.float64, copy=True)
    assert values.shape == (case['state_width'],)
    assert digest_array(values) == case['raw_float64_sha256']
    return values


def current_observation(obs):
    from robosuite.utils.transform_utils import quat2axisangle

    image = np.ascontiguousarray(obs['agentview_image'][::-1, ::-1])
    wrist = np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1, ::-1])
    proprio = np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']),
                              obs['robot0_gripper_qpos']]).astype(np.float32)
    assert image.shape == wrist.shape == (256, 256, 3) and image.dtype == wrist.dtype == np.uint8
    assert proprio.shape == (8,) and np.isfinite(proprio).all()
    return image, wrist, proprio


@contextmanager
def initialized(env_type, case, warmup_steps):
    state = official_state(case)
    assert warmup_steps == 10
    seed = case['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    env = env_type(bddl_file_name=case['virtual_bddl'], camera_heights=256, camera_widths=256)
    try:
        env.seed(seed)
        env.reset()
        assert env.get_sim_state().shape == state.shape
        env.set_init_state(state)
        for _ in range(warmup_steps):
            obs, _, _, _ = env.step(WARMUP)
        yield env, obs
    finally:
        env.close()


def signature(env, obs, case):
    from libero.libero.envs.bddl_utils import get_problem_info

    image, wrist, proprio = current_observation(obs)
    for pixels in (image, wrist):
        assert pixels.max() > pixels.min(), 'Blank camera image'
    physical = env.get_sim_state()
    assert np.isfinite(physical).all() and physical.shape == (case['state_width'],)
    instructions = get_problem_info(case['bddl'])['language_instruction']
    assert instructions and instructions == env.language_instruction
    robots = [type(robot.robot_model).__name__ for robot in env.robots]
    variant = case['expected_robot_variant']
    assert len(robots) == 1 and robots[0].endswith('Panda' + (str(variant) if variant else '')), robots
    assert env.noise == case['expected_noise_code']
    camera = env.sim.model
    camera_settings = {}
    for name in ('agentview', 'robot0_eye_in_hand'):
        index = camera.camera_name2id(name)
        camera_settings[name] = dict(position=camera.cam_pos[index].tolist(), quaternion=camera.cam_quat[index].tolist(),
                                     vertical_fov=float(camera.cam_fovy[index]))
    return dict(image_sha256=hash_array(image), wrist_sha256=hash_array(wrist), proprio_sha256=hash_array(proprio),
                instruction=instructions, post_warmup_simulator_state_sha256=digest_array(physical),
                goal_before_policy=bool(env.check_success()), robot=robots[0], noise_code=env.noise,
                camera_settings=camera_settings)
