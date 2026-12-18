"""Verify one locked Sensor Noise case with the vendor RGB path on a GPU."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write

from .heldout_candidates import OUTPUT, state_rows
from .inventory import OUT, ROOT
from .smoke_layout_reset import WARMUP


def signature(env, obs):
    result = {}
    for key in ('agentview_image', 'robot0_eye_in_hand_image'):
        pixels = np.ascontiguousarray(obs[key])
        assert pixels.shape == (256, 256, 3) and pixels.dtype == np.uint8 and pixels.max() > pixels.min()
        result[key] = hashlib.sha256(pixels.tobytes()).hexdigest()
    result['physical_state'] = hashlib.sha256(np.ascontiguousarray(env.get_sim_state()).tobytes()).hexdigest()
    return result


def observe(env_class, path, state, seed, expected_noise):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = env_class(bddl_file_name=str(path), camera_heights=256, camera_widths=256)
    try:
        assert env.noise == expected_noise
        env.seed(seed)
        env.reset()
        assert env.get_sim_state().shape == state.shape
        initial = signature(env, env.set_init_state(state.copy()))
        for _ in range(10):
            obs, *_ = env.step(WARMUP)
        return dict(initial=initial, warm=signature(env, obs))
    finally:
        env.close()


def main():
    allocation()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    manifest = json.loads(OUTPUT.read_text())
    readback = json.loads((OUT / 'heldout_candidate_state_readback.json').read_text())
    assert readback['candidate_manifest_sha256'] == sha(OUTPUT)
    case = next(row for row in manifest['ood'] if row['official_id'] == 1775)
    assert case['category'] == 'Sensor Noise'
    bddl, state_path = Path(case['bddl']), Path(case['state_path'])
    assert sha(bddl) == case['bddl_sha256'] and sha(state_path) == case['state_file_sha256']
    state = state_rows(state_path, False)[case['init_state_id']]
    assert digest(state.tolist()) == case['state_row_sha256']
    values = np.asarray(state, dtype=np.float64)
    job = os.environ['SLURM_JOB_ID']
    vendor = ROOT / 'alignment/vendor/LIBERO-plus'
    sys.path.insert(0, str(vendor))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
    from bind_egl_cuda import bind_egl_to_current_cuda

    out = OUT / f'heldout_sensor_GPU_{job}'
    binding = bind_egl_to_current_cuda(out)
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor)
    name, noise = case['name'].rsplit('_noise_', 1)
    noise_file = bddl.with_name(case['name'] + '.bddl')
    control_file = bddl.with_name(name + '_noise_0.bddl')
    first = observe(env_wrapper.OffScreenRenderEnv, noise_file, values, case['seed'], int(noise))
    second = observe(env_wrapper.OffScreenRenderEnv, noise_file, values, case['seed'], int(noise))
    control = observe(env_wrapper.OffScreenRenderEnv, control_file, values, case['seed'], 0)
    assert first == second
    assert first['warm']['physical_state'] == control['warm']['physical_state']
    assert first['warm']['agentview_image'] != control['warm']['agentview_image']
    assert first['warm']['robot0_eye_in_hand_image'] == control['warm']['robot0_eye_in_hand_image']
    write(out / 'completed.json', dict(utc=now(), status='locked_sensor_noise_rendered_repeatable', GPU_job=job,
        manifest_sha256=sha(OUTPUT), official_id=case['official_id'], init_state_id=case['init_state_id'],
        noise_code=int(noise), binding=binding, repeated_matches=True, same_physics=True,
        perturbed_external_RGB_hash=True, unchanged_wrist_RGB_hash=True,
        noisy=first, noise_zero_control=control, policy_loaded=False, new_policy_rollouts=0))


if __name__ == '__main__':
    main()
