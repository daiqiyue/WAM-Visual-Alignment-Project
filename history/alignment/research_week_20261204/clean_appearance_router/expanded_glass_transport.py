"""Compare official and batched glass rendering during a fixed simulator pulse."""

import hashlib
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import numpy as np
import torch

from expanded_plus.environment import bind_renderer, initialized, signature
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from v33.common import allocation, now
from v125_plus_glass_replay.exact_glass import build_fast, same_rng
from v125_plus_glass_replay.verify_cpu import VENDOR
from .expanded_panel import HERE, checked_execution, locked_inputs


CERTIFICATE = HERE / 'expanded_glass_cpu_parity.json'
LEVELS = (4, 5, 7)
ACTION_PULSE = ((.05, 0, 0, 0, 0, 0, -1),) * 8 + ((-.05, .025, 0, 0, 0, 0, -1),) * 8


def digest_rng(state):
    kind, keys, pos, gaussian, cached = state
    value = hashlib.sha256(kind.encode())
    value.update(keys.tobytes())
    value.update(repr((pos, gaussian, cached)).encode())
    return value.hexdigest()


def fixtures(cases):
    return [min((case for case in cases.values() if case['expected_noise_code'] == 40 + level),
                key=lambda case: case['official_id']) for level in LEVELS]


def observe(env_type, case, wrapper, noise):
    output, rng, latencies = [], [], []
    with patch.object(wrapper, 'glass_blur', noise), initialized(env_type, case, 10) as (env, obs):
        output.append(signature(env, obs, case))
        rng.append(np.random.get_state())
        for action in ACTION_PULSE:
            start = time.monotonic()
            obs, _, _, _ = env.step(list(action))
            latencies.append(time.monotonic() - start)
            output.append(signature(env, obs, case))
            rng.append(np.random.get_state())
    return output, rng, latencies


def main():
    place = allocation()
    _, _, cases, witnesses = locked_inputs()
    identity, _ = checked_execution(cases)
    prior = panel.read(CERTIFICATE)
    assert {r['severity'] for r in prior['rows']} == set(LEVELS)
    assert all(r['byte_exact'] and r['rng_exact'] for r in prior['rows'])
    assert panel.sha(VENDOR) == prior['vendor_sha256'] and panel.sha(Path(prior['library'])) == prior['library_sha256']
    torch.set_num_threads(4)
    folder = HERE / f"expanded_glass_transport_{place['JobId']}"
    folder.mkdir()
    binding, env_type = bind_renderer(folder)
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve() == VENDOR.resolve()
    official = env_wrapper.glass_blur
    fast = build_fast(prior['library'], official)
    rows = []
    for case in fixtures(cases):
        outputs, random_states, ordinary_speed = observe(env_type, case, env_wrapper, official)
        reproduced, replay_rng, replay_speed = observe(env_type, case, env_wrapper, fast)
        assert len(outputs) == len(reproduced) == 1 + len(ACTION_PULSE)
        cid = case['case_id']
        assert outputs[0]['post_warmup_simulator_state_sha256'] == witnesses[cid]['post_warmup_simulator_state_sha256']
        assert outputs == reproduced, [i for i, pair in enumerate(zip(outputs, reproduced, strict=True)) if pair[0] != pair[1]]
        assert all(same_rng(a, b) for a, b in zip(random_states, replay_rng, strict=True))
        row = dict(case=cid, code=case['expected_noise_code'], observed_transitions=len(ACTION_PULSE),
                   identical_observations=outputs, identical_rng=[digest_rng(rng) for rng in random_states],
                   median_native_step_seconds=median(ordinary_speed), median_batched_step_seconds=median(replay_speed))
        rows.append(row)
        panel.write(folder / f'{cid}.json', row)
        print('glass pulse parity', cid, row['code'], row['median_native_step_seconds'], row['median_batched_step_seconds'], flush=True)
    panel.write(folder / 'verified.json', dict(utc=now(), allocation=place, execution=identity, source=panel.sha(Path(__file__)),
                cpu_parity=panel.sha(CERTIFICATE), binding=binding, rows=rows, fixed_pulse=ACTION_PULSE,
                trained_policy_calls=0, new_policy_rollouts=0, scope='Fixed-pulse renderer parity; native scored evaluation unchanged.'))


if __name__ == '__main__':
    main()
