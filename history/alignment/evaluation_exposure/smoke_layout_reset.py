"""Check vendor Objects Layout reset behavior before adding a policy evaluator."""
import hashlib
import csv
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from v33.common import now, sha, write

from .inventory import DEVELOPMENT, OUT, REGISTRY, ROOT

SEED = 7
WARMUP = [0, 0, 0, 0, 0, 0, -1]


def digest_array(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).tobytes()).hexdigest()


def reset_case(control_env, bddl_path, raw_state):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    env = control_env(bddl_file_name=str(bddl_path), has_renderer=False,
                      has_offscreen_renderer=False, use_camera_obs=False)
    try:
        env.seed(SEED)
        env.reset()
        before = env.get_sim_state()
        assert before.shape == raw_state.shape, (bddl_path.name, before.shape, raw_state.shape)
        env.set_init_state(raw_state.copy())
        restored = env.get_sim_state().copy()
        for _ in range(10):
            env.step(WARMUP)
        after = env.get_sim_state().copy()
        assert restored.shape == after.shape == raw_state.shape
        assert np.isfinite(restored).all() and np.isfinite(after).all()
        return dict(state_width=after.size, raw_equals_restored=np.array_equal(raw_state, restored),
                    restored_sha256=digest_array(restored), after_ten_steps_sha256=digest_array(after))
    finally:
        env.close()


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    vendor = ROOT / 'alignment/vendor/LIBERO-plus'
    sys.path.insert(0, str(vendor))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
    from libero.libero.envs.env_wrapper import ControlEnv
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor)
    # The vendor benchmark module initializes all suites on import. This workspace
    # has the Long assets. Load its exact per-variant paths and official reshape.
    package = vendor / 'libero/libero'
    layout_audit = OUT / 'layout_state_load_completed.json'
    data = json.loads(layout_audit.read_text())
    assert data['finite_loaded_states'] == 312
    registry = {row['name']: row for row in json.loads(REGISTRY.read_text())['libero_10']}
    coverage_path = OUT / 'layout_custom_asset_coverage.csv'
    coverage = json.loads((OUT / 'layout_custom_asset_coverage.json').read_text())
    assert sha(coverage_path) == coverage['csv_sha256']
    with coverage_path.open(newline='') as stream:
        candidates = {row['name'] for row in csv.DictReader(stream)
                      if row['local_custom_object_files_complete'] == 'True' and row['official_id'] != '1934'}
    tasks = [row['base_task_name'] for row in json.loads(DEVELOPMENT.read_text())['clean']]
    results = []
    for task in tasks:
        subset = [row for row in data['variants'] if row['name'].startswith(task + '_')
                  and row['name'] in candidates]
        fixture = min(subset, key=lambda row: (row['state_width'] == row['base_state_width'], row['name']))
        name = fixture['name']
        assert registry[name]['category'] == 'Objects Layout'
        bddl_path = package / 'bddl_files/libero_10' / (name + '.bddl')
        assert bddl_path.is_file() and bddl_path.name == name + '.bddl'
        initial_path = REGISTRY.parents[1] / 'init_files/libero_newobj/libero_10' / (name + '.pruned_init')
        assert sha(initial_path) == fixture['asset_sha256']
        states = np.asarray(torch.load(initial_path, map_location='cpu', weights_only=False),
                            dtype=np.float64).reshape(1, -1)
        assert states.shape == (1, fixture['state_width'])
        assert np.isfinite(states).all()
        first = reset_case(ControlEnv, bddl_path, states[0])
        second = reset_case(ControlEnv, bddl_path, states[0])
        assert first == second, (name, first, second)
        row = dict(task=task, variant=name, official_registry_id=registry[name]['id'],
                   state_asset_sha256=sha(initial_path),
                   bddl_sha256=sha(bddl_path), raw_sha256=digest_array(states[0]),
                   base_state_width=fixture['base_state_width'], two_independent_resets_exact=True, **first)
        results.append(row)
        print(json.dumps(row), flush=True)
    assert len(results) == 10
    write(OUT / ('layout_reset_CPU_' + os.environ['SLURM_JOB_ID'] + '.json'), dict(
        utc=now(), status='ten_official_layout_physics_resets_repeated_exactly', cases=results,
        source_sha256=sha(__file__), layout_asset_audit_sha256=sha(layout_audit),
        engine_source_sha256=sha(env_wrapper.__file__), official_registry_sha256=sha(REGISTRY),
        case_scope='One deterministic locally covered environment fixture per task. Excludes previous layout smoke ID1934.',
        layout_asset_coverage_sha256=sha(coverage_path),
        fixed_warmup_steps=200, policy_actions=0, rendered_images=0, new_rollouts=0))


if __name__ == '__main__':
    main()
