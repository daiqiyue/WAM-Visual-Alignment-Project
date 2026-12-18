"""Reserve and qualify a new camera panel without reading policy outcomes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from evaluation_exposure.heldout_candidates import case_record, exposure, state_rows
from v33.common import digest

from .qualify import ALIGN, HERE, read, sha, write
from .qualify_camera_panel import CANDIDATES as PREVIOUS, setup
from .reserve_camera_panel import choose, language


PLAN = HERE / 'camera_followup_candidates.json'


def reserve():
    inventory = ALIGN / 'evaluation_scope_20261115/long_variants_inventory.csv'
    capacity = HERE / 'holdout_capacity.json'
    prior = read(PREVIOUS)
    audit = read(capacity)
    assert sha(inventory) == audit['inventory'] == prior['inventory'] and sha(capacity) == prior['availability']
    paths = [Path(name) for name in audit['scanned']]
    reservation = ALIGN / 'evaluation_reservation_20261115/reservation_manifest_reconciled.json'
    assert all(sha(path) == audit['scanned'][str(path)]['sha256'] for path in paths)
    with inventory.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    names, used = exposure([path for path in paths if path != reservation], {row['name'] for row in rows})
    names.update(row['name'] for row in read(reservation)['plus_cases'] if row['known_protocol_exposure'])
    assert len(names) == audit['excluded_recorded_names']
    names.update(row['name'] for row in prior['camera'])
    used.update(prior['initial_rows'])
    assert set(prior['prior_used_index_numbers']) <= used
    by_task = defaultdict(list)
    for row in rows:
        if (row['category'] == 'Camera Viewpoints' and row['name'] not in names
                and Path(row['bddl']).is_file() and Path(row['official_initial_states']).is_file()):
            by_task[int(row['base_task_index'])].append(row)
    assert set(by_task) == set(range(10)) and min(map(len, by_task.values())) >= 4
    selected = {task: choose(by_task[task], 4) for task in range(10)}
    state_paths = {task: Path(variants[0]['official_initial_states']) for task, variants in selected.items()}
    states = {task: state_rows(path, False) for task, path in state_paths.items()}
    indices = [row for row in range(min(map(len, states.values()))) if row not in used][:2]
    assert len(indices) == 2 and not set(indices) & set(prior['initial_rows'])
    clean, camera = [], []
    for task, variants in selected.items():
        task_name = variants[0]['base_task_name']
        state_path = state_paths[task]
        clean_bddl = Path(variants[0]['bddl']).with_name(f'{task_name}.bddl')
        instruction = language(clean_bddl)
        for index in indices:
            clean.append(dict(case_id=f'camera_followup_clean_t{task:02d}_i{index:02d}', task_index=task,
                              task=task_name, category='Clean', init_state_id=index, seed=7,
                              state_path=str(state_path), state_file_sha256=sha(state_path),
                              state_row_sha256=digest(states[task][index].tolist()), state_width=states[task].shape[1],
                              bddl=str(clean_bddl), bddl_sha256=sha(clean_bddl)))
        for rank, original in enumerate(variants):
            assert Path(original['official_initial_states']) == state_path and original['base_task_name'] == task_name
            assert language(original['bddl']) == instruction and original['base_state_shortcut_matches_official'] == 'True'
            entry = case_record(original, indices[rank % 2], states[task], names)
            assert not entry['official_name_in_recorded_sources']
            camera.append(dict(entry, case_id=f"camera_followup_plus_{entry['official_id']:04d}_i{entry['init_state_id']:02d}"))
    assert len(clean) == 20 and len(camera) == len({row['official_id'] for row in camera}) == 40
    inputs = (inventory, PREVIOUS, capacity, Path(__file__), HERE / 'FOLLOWUP_RESET.sbatch')
    write(PLAN, dict(candidates='reserved_unscored', case_selection='task, availability, difficulty, and prior exposure only',
                     sources={str(path): sha(path) for path in inputs}, initial_rows=indices, clean=clean,
                     camera=camera, model_training_inputs=0, policy_rollouts=0))
    print('reserved camera follow-up', indices, len(clean), len(camera), flush=True)


def reset():
    import torch
    from expanded_plus.environment import bind_renderer, initialized, signature
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    plan = read(PLAN)
    assert all(sha(Path(path)) == digest for path, digest in plan['sources'].items())
    assert plan['candidates'] == 'reserved_unscored' and plan['model_training_inputs'] == plan['policy_rollouts'] == 0
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    folder = HERE / f"followup_reset_GPU_{allocation['JobId']}"
    folder.mkdir()
    _, env_type = bind_renderer(folder / 'renderer')
    records = [setup(case) for case in plan['clean'] + plan['camera']]
    anchors, counts = {}, Counter()
    with (folder / 'resets.jsonl').open('x', buffering=1) as log:
        for case in records:
            observations = []
            for _ in range(2):
                with initialized(env_type, case, 10) as (env, observation):
                    observations.append(signature(env, observation, case))
            first, repeated = observations
            key = case['task_index'], case['init_state_id']
            perturbation = case['category'] == 'Camera Viewpoints'
            if not perturbation:
                anchors[key] = first
            anchor = anchors[key]
            checks = dict(repeated_exact=first == repeated and not first['goal_before_policy'],
                          matched_physics=all(first[k] == anchor[k] for k in
                                              ('post_warmup_simulator_state_sha256', 'proprio_sha256', 'instruction')),
                          wrist_rgb_unchanged=first['wrist_sha256'] == anchor['wrist_sha256'],
                          changed_only_expected_view=(first['image_sha256'] != anchor['image_sha256']) == perturbation,
                          camera_settings_changed=first['camera_settings'] != anchor['camera_settings'])
            counts.update({name: int(value) for name, value in checks.items()})
            log.write(json.dumps(dict(case=case['case_id'], case_spec=case, category=case['category'], first=first,
                                      **checks)) + '\n')
            print(case['case_id'], checks, flush=True)
    expected = dict(repeated_exact=60, matched_physics=60, wrist_rgb_unchanged=60,
                    changed_only_expected_view=60, camera_settings_changed=40)
    admitted = dict(counts) == expected
    write(folder / 'completed.json', dict(plan=sha(PLAN), counts=counts, passed=admitted, raw=sha(folder / 'resets.jsonl'),
                                          job=allocation['JobId'], scored_rollouts=0, training_inputs=0))
    assert admitted, dict(counts)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('reserve', 'reset'))
    args = parser.parse_args()
    (reserve if args.mode == 'reserve' else reset)()
