"""Qualify repeated reset identity for the separately reserved camera panel."""

from collections import Counter
from pathlib import Path
import json

import numpy as np

from .qualify import HERE, read, sha, write


CANDIDATES = HERE / 'camera_candidates.json'


def setup(case):
    from evaluation_exposure.heldout_candidates import state_rows
    from evaluation_exposure.smoke_layout_reset import digest_array
    from v33.common import digest

    path = Path(case['state_path'])
    state = state_rows(path, False)[case['init_state_id']]
    assert digest(state.tolist()) == case['state_row_sha256']
    raw = np.asarray(state, dtype=np.float64)
    assert raw.shape == (case['state_width'],) and sha(path) == case['state_file_sha256']
    bddl = Path(case['bddl'])
    assert sha(bddl) == case['bddl_sha256']
    virtual = bddl if case['category'] == 'Clean' else bddl.with_name(case['name'] + '.bddl')
    return dict(case, raw_float64_sha256=digest_array(raw), virtual_bddl=str(virtual), expected_robot_variant=0,
                expected_noise_code=0)


def main():
    import torch
    from expanded_plus.environment import bind_renderer, initialized, signature
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    plan = read(CANDIDATES)
    assert plan['candidates'] == 'reserved_unscored' and not plan['model_training_inputs'] and not plan['policy_rollouts']
    records = [setup(case) for case in plan['clean'] + plan['camera']]
    assert len(records) == len({case['case_id'] for case in records}) == 60
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    folder = HERE / f"reset_gpu_{allocation['JobId']}"
    folder.mkdir()
    _, env_type = bind_renderer(folder / 'renderer')
    clean_anchors = {}
    counts = Counter()
    with (folder / 'resets.jsonl').open('x', buffering=1) as log:
        for case in records:
            observed = []
            for _ in range(2):
                with initialized(env_type, case, 10) as (env, observation):
                    observed.append(signature(env, observation, case))
            first, repeated = observed
            exact = first == repeated and not first['goal_before_policy']
            key = case['task_index'], case['init_state_id']
            if case['category'] == 'Clean':
                clean_anchors[key] = first
            anchor = clean_anchors[key]
            shared_physics = all(first[k] == anchor[k] for k in ('post_warmup_simulator_state_sha256', 'proprio_sha256', 'instruction'))
            moved_camera = first['camera_settings'] != anchor['camera_settings']
            counts['exact_reset'] += exact
            counts['same_clean_physics'] += shared_physics
            counts['camera_settings_changed'] += moved_camera
            log.write(json.dumps(dict(case=case['case_id'], category=case['category'], repeated_exact=exact,
                                      same_clean_physics=shared_physics, changed_camera=moved_camera,
                                      first=first, case_spec=case)) + '\n')
            print(case['case_id'], exact, shared_physics, moved_camera, flush=True)
    admitted = dict(exact_reset=60, same_clean_physics=60, camera_settings_changed=40)
    write(folder / 'completed.json', dict(candidate_manifest=sha(CANDIDATES), source=sha(Path(__file__)),
                                        job=allocation['JobId'], case_count=len(records), counts=counts,
                                        all_qualified=dict(counts) == admitted,
                                        raw_receipt=sha(folder / 'resets.jsonl'), policy_rollouts=0, optimizer_updates=0))
    assert counts == admitted


if __name__ == '__main__':
    main()
