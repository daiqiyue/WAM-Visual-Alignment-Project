"""Use the incumbent simulator setup with an explicit executed prefix length."""
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import torch

from v33.common import ROOT, write
from v3.evaluate import Proxy
from expanded_plus.environment import current_observation, hash_array


def run_plus(proxy, spec, destination, package):
    from libero.libero.envs import OffScreenRenderEnv
    from run_diagnostic import mp4
    from wrappers.models import CurrentObservation

    seed = spec['policy_seed']
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    bddl_base = package / 'bddl_files/libero_10'
    virtual = bddl_base / (spec['name'] + '.bddl')
    bddl = bddl_base / (spec['name'].split('_view_')[0] + '.bddl')
    instruction = re.search(r'\(:language\s+(.*?)\)', bddl.read_text()).group(1)
    raw_file = package / 'init_files/libero_10' / (spec['base_task_name'] + '.pruned_init')
    raw = torch.load(raw_file, map_location='cpu', weights_only=False)[spec['init_state_id']]
    env = OffScreenRenderEnv(bddl_file_name=str(virtual), camera_heights=256, camera_widths=256)
    frames, actions = [], []
    try:
        env.seed(seed)
        env.reset()
        obs = env.set_init_state(raw)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        np.save(destination / 'initial_sim_state.npy', env.sim.get_state().flatten())
        write(destination / 'raw_initial_state.json', dict(source=str(raw_file), init_state_id=spec['init_state_id'],
                                                           raw_sha256=hash_array(np.asarray(raw, dtype=np.float64))))
        reason, success = '520_step_limit', False
        for step in range(520):
            image, wrist, proprio = current_observation(obs)
            frames.append(np.concatenate([image, wrist], axis=1))
            index = step % proxy.replan_steps
            if index == 0:
                chunk = proxy.action(CurrentObservation(image, wrist, proprio, instruction), seed)
            action = np.array(chunk[index], copy=True)
            action[6] = 1 if action[6] < .5 else -1
            obs, _, done, _ = env.step(action.tolist())
            actions.append(action)
            success = bool(env.check_success())
            if success or done:
                reason = 'simulator_success' if success else 'simulator_done'
                break
    finally:
        env.close()
    np.save(destination / 'actions.npy', np.asarray(actions))
    mp4(destination / 'simulator_rollout.mp4', frames, 20)
    return dict(status='completed', steps=len(actions), success=success, termination_reason=reason,
                exceptions=[], replan_steps=proxy.replan_steps, package=str(package))


def worker(pipe, suite, out, mode):
    try:
        from simulator_logging import prepare_simulator_logging
        from bind_egl_cuda import bind_egl_to_current_cuda

        if suite == 'clean':
            vendor = ROOT / 'phase1/vendor/LIBERO'
            os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'phase1/configs/libero')
        else:
            assert suite == 'plus'
            vendor = ROOT / 'alignment/vendor/LIBERO-plus'
            os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
        sys.path.insert(0, str(vendor))
        out = Path(out)
        prepare_simulator_logging(out)
        bind_egl_to_current_cuda(out / 'bond')
        from libero.libero.envs import env_wrapper

        assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor)
        torch.set_num_threads(8)
        if suite == 'clean':
            from libero.libero import benchmark
            from run_diagnostic import rollout

            collection = benchmark.get_benchmark_dict()['libero_10']()
            instructions = {collection.get_task(i).name: collection.get_task(i).language for i in range(collection.n_tasks)}
        proxy = Proxy(pipe, mode)
        proxy.replan_steps = 4
        while True:
            command = pipe.recv()
            if command[0] == 'stop':
                return
            _, spec, destination = command
            if suite == 'clean':
                result = rollout(proxy, instructions[spec['base_task_name']], Path(destination),
                                 initialization_seed=7, init_state_id=spec['init_state_id'], record_video=True)
            else:
                result = run_plus(proxy, spec, Path(destination), vendor / 'libero/libero')
            pipe.send(('result', result))
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()
