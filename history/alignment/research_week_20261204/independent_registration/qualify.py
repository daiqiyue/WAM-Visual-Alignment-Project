"""Qualify the reserved official starts without opening a policy."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import traceback

from expanded_plus.environment import bind_renderer, initialized, signature
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from v499_authorized_ice_evaluation.dispatch import live_allocation

from .reserve import CATEGORIES, HERE, RESERVATION


VISUAL = {'Camera Viewpoints', 'Background Textures', 'Light Conditions', 'Sensor Noise'}
PIXELS = ('image_sha256', 'wrist_sha256')
PHYSICS = ('post_warmup_simulator_state_sha256', 'proprio_sha256')


def checked_reservation():
    selection = read(RESERVATION)
    assert all(sha(Path(path)) == h for path, h in selection['sources'].items())
    assert selection['cases'] == 140 and selection['plus_training_inputs'] == 0
    assert not selection['prior_policy_scores_used_for_selection']
    return selection


def captures(env_type, case):
    observed = []
    for _ in range(2):
        with initialized(env_type, case, 10) as (env, obs):
            observed.append(signature(env, obs, case))
    first, second = observed
    assert first == second, f"Reset differs in {[key for key in first if first[key] != second[key]]}"
    assert not first['goal_before_policy']
    return first


def admit(case, first, anchor, anchor_spec):
    category = case['category']
    assert first['instruction'] == anchor['instruction']
    if category in VISUAL:
        assert case['raw_float64_sha256'] == anchor_spec['raw_float64_sha256']
        assert all(first[name] == anchor[name] for name in PHYSICS), 'Visual variant differs in initial physics'
        assert any(first[name] != anchor[name] for name in PIXELS), 'No visible camera difference after reset'
    if category == 'Camera Viewpoints':
        external = 'agentview'
        assert first['camera_settings'][external] != anchor['camera_settings'][external], 'Camera pose unchanged'
        assert first['wrist_sha256'] == anchor['wrist_sha256'], 'The wrist image also changed on the viewpoint variant'
    if category == 'Objects Layout':
        assert case['state_resolution'] == 'variant_layout'
        assert case['raw_float64_sha256'] != anchor_spec['raw_float64_sha256']


def run(slot):
    import torch

    decision = checked_reservation()
    scene_proof = HERE / 'scene_assets_verified.json'
    assert read(scene_proof)['reservation'] == sha(RESERVATION)
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(2)
    out = HERE / f"qualified_GPU_{allocation['JobId']}"
    out.mkdir()
    _, env_type = bind_renderer(out / 'renderer')
    starts, attempts = {}, []
    prefix = 'qualification_progress'
    for key, anchor in decision['anchors'].items():
        if anchor['task_index'] % 2 != slot:
            continue
        witness = captures(env_type, anchor)
        starts[key + '|Clean'] = dict(case=anchor, witness=witness, rank=0)
        print('qualified', key, 'Clean', anchor['case_id'], flush=True)
        for category in CATEGORIES[1:]:
            cell = key + '|' + category
            for rank, candidate in enumerate(decision['alternatives'][cell]):
                try:
                    first = captures(env_type, candidate)
                    admit(candidate, first, witness, anchor)
                except Exception:
                    attempts.append(dict(cell=cell, case=candidate['case_id'], rank=rank,
                                         passed=False, error=traceback.format_exc()))
                    write(out / f'{prefix}_{len(attempts):03d}.json', dict(starts=starts, attempts=attempts))
                    print('rejected by reset', cell, candidate['case_id'], flush=True)
                    continue
                starts[cell] = dict(case=candidate, witness=first, rank=rank)
                attempts.append(dict(cell=cell, case=candidate['case_id'], rank=rank, passed=True))
                print('qualified', cell, candidate['case_id'], rank, flush=True)
                break
            assert attempts
            if cell in starts:
                write(out / f'{prefix}_{len(attempts):03d}.json', dict(starts=starts, attempts=attempts))
            assert cell in starts, f'All declared reserves failed at {cell}'
    assert Counter(row['case']['category'] for row in starts.values()) == dict.fromkeys(CATEGORIES, 10)
    write(out / 'verified.json', dict(reservation=sha(RESERVATION), job=allocation['JobId'], slot=slot,
                                      starts=starts, attempts=attempts, passed=True, policy_rollouts=0,
                                      scene_assets=sha(scene_proof), plus_training_inputs=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('slot', type=int, choices=(0, 1))
    run(parser.parse_args().slot)
