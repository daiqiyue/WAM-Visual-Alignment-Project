"""Execute current-observation policies on the qualified official Plus reset path."""
import random
import time
import traceback
from pathlib import Path

import numpy as np

from v33.common import write
from .environment import bind_renderer, current_observation, hash_array, initialized, signature
from .protocol import read
from v3.evaluate import Policy, Proxy


class PairedPolicy(Policy):
    def __init__(self, runtime):
        super().__init__(runtime)
        self.destination = None

    def reset(self):
        random.seed(7)
        return super().reset()

    def action(self, current, seed):
        if self.destination is not None and self.calls == 0:
            guard = read(self.destination / 'canonical_start_guard.json')
            observed = dict(image_sha256=hash_array(current.image), wrist_sha256=hash_array(current.wrist_image),
                            proprio_sha256=hash_array(current.proprio), instruction=current.instruction)
            assert guard['passed'] and all(observed[k] == guard['actual'][k] for k in observed)
            write(self.destination / 'first_actor_input.json', observed)
        return super().action(current, seed)


def drive(env, observation, proxy, instruction, seed, step_limit, frames):
    from wrappers.models import CurrentObservation

    actions = []
    for step in range(step_limit):
        if step % 8 == 0 or frames is not None:
            image, wrist, proprio = current_observation(observation)
            if frames is not None:
                frames.append(np.concatenate([image, wrist], axis=1))
        if step % 8 == 0:
            chunk = proxy.action(CurrentObservation(image, wrist, proprio, instruction), seed)
            assert chunk.shape == (8, 7) and np.isfinite(chunk).all()
        action = chunk[step % 8].copy()
        action[6] = 1 if action[6] < .5 else -1
        observation, _, done, _ = env.step(action.tolist())
        actions.append(action)
        success = bool(env.check_success())
        if success or done:
            return actions, success, 'simulator_success' if success else 'simulator_done'
    return actions, False, '520_step_limit' if step_limit == 520 else 'short_transport_probe_limit'


def trial(env_type, proxy, case, dest, canonical, smoke):
    started = time.monotonic()
    limit = 16 if smoke else 520
    assert case['seed'] == 7
    if smoke:
        # A short, already exposed fixture can establish its own expected start.
        assert canonical is None
        with initialized(env_type, case, 10) as (env, obs):
            canonical = signature(env, obs, case)
    assert canonical is not None
    frames = None if smoke else []
    with initialized(env_type, case, 10) as (env, obs):
        observed = signature(env, obs, case)
        write(dest / 'canonical_start_guard.json', dict(passed=observed == canonical, actual=observed, expected=canonical))
        assert observed == canonical, [key for key in canonical if observed[key] != canonical[key]]
        assert not observed['goal_before_policy'], 'Official environment is already solved after warmup'
        np.save(dest / 'initial_sim_state.npy', env.get_sim_state())
        write(dest / 'raw_initial_state_guard.json', dict(passed=True, source=case['state_path'],
              requested_init_state_id=case['init_state_id'], float64_sha256=case['raw_float64_sha256']))
        actions, reached, reason = drive(env, obs, proxy, observed['instruction'], case['seed'], limit, frames)
    np.save(dest / 'actions.npy', np.asarray(actions))
    if frames is not None:
        from run_diagnostic import mp4

        mp4(dest / 'simulator_rollout.mp4', frames, 20)
    return dict(status='completed', case_id=case['case_id'], official_id=case.get('official_id'),
                category=case['category'], task_index=case['task_index'], steps=len(actions),
                termination_reason=reason, success=None if smoke else reached, reached_goal_during_probe=reached if smoke else None,
                transport_probe_only=smoke, seconds=time.monotonic()-started, exceptions=[])


def renderer(pipe, root, name, smoke=False):
    """Keep MuJoCo and the action network in separate processes."""
    try:
        _, env_type = bind_renderer(Path(root))
        while True:
            command = pipe.recv()
            if command[0] == 'stop':
                return
            _, spec, destination = command
            result = trial(env_type, Proxy(pipe, name), spec['case'], Path(destination), spec['canonical_start'], smoke)
            pipe.send(('result', result))
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()
