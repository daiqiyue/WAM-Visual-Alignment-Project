"""Reserve a larger independent Long panel using only assets and exposure metadata."""

import ast
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluation_exposure.heldout_candidates import case_record
from evaluation_exposure.layout_asset_coverage import object_asset_paths
from evaluation_exposure.smoke_layout_reset import digest_array
from research_week_20261204.camera_geometry_gate import landmark_camera_reservation as camera
from v33.common import digest
from . import confirmatory_capacity as capacity, layout_dependencies as assets


HERE, read, sha, write = capacity.HERE, camera.read, camera.sha, camera.write
LOCK = HERE / 'broad_confirmation_candidates.json'
EXPOSURE = HERE / 'broad_confirmation_exposure.json'
TAG = 'broad-long-confirmation-r1'
DIFFICULTIES = (1, 2, 4, 5)


def state_id(state):
    return digest_array(np.array(state, dtype=np.float64, copy=True))


def reserve_anchors(task, template, blocked_indices, blocked_hashes, taken):
    states = capacity.states(template['state_path'])
    options = []
    for index, state in enumerate(states):
        if index in blocked_indices:
            continue
        row_hash, physical = digest(state.tolist()), state_id(state)
        if row_hash not in blocked_hashes and physical not in blocked_hashes and physical not in taken:
            options.append((index, row_hash, physical))
    fixed = {key: template[key] for key in ('category', 'task_index', 'task', 'seed', 'state_path', 'state_file_sha256',
                                           'state_width', 'bddl', 'bddl_sha256')}
    assert sha(Path(fixed['state_path'])) == fixed['state_file_sha256'] and sha(Path(fixed['bddl'])) == fixed['bddl_sha256']
    selected = []
    for i, row, physical in sorted(options, key=lambda item: digest([TAG, task, 'state', item[0]])):
        if physical in taken:
            continue
        selected.append(capacity.earlier.specification(dict(fixed, init_state_id=i, state_row_sha256=row), states))
        taken.add(physical)
        if len(selected) == len(DIFFICULTIES):
            break
    assert len(selected) == len(DIFFICULTIES), (task, len(selected))
    return selected, states, len(options)


@lru_cache(maxsize=None)
def missing_for(roots):
    return tuple(assets.missing_local(roots))


def audited_exposure(catalog):
    earlier = capacity.earlier
    reservation = read(earlier.RESERVATION)
    completed = sorted(earlier.HERE.glob('qualified_GPU_*/verified.json'))
    assert {read(path)['slot'] for path in completed if read(path)['passed']} == {0, 1}
    assert all(read(path)['reservation'] == sha(earlier.RESERVATION) for path in completed)
    attempted = {row['case'] for path in completed for row in read(path)['attempts']}
    partials = sorted(earlier.HERE.glob('qualified_GPU_*/qualification_progress.json'))
    logs = sorted(earlier.HERE.glob('qualify-*.log'))
    scan = earlier.seen_variants

    def with_observation_proof(files, *args):
        proof = (set(files) - {earlier.RESERVATION}) | set(completed + partials + logs)
        return scan(sorted(proof), *args)

    with patch.object(earlier, 'seen_variants', with_observation_proof):
        seen, indices, hashes, evidence = camera.exposure(catalog)
    planned = set()
    for alternatives in reservation['alternatives'].values():
        for case in alternatives:
            planned.add(case['name'])
            if case['category'] != capacity.LAYOUT or case['case_id'] in attempted:
                seen.add(case['name'])
                hashes.update((case['state_row_sha256'], case['raw_float64_sha256']))
                if case['category'] != capacity.LAYOUT:
                    indices[case['task_index']].add(case['init_state_id'])
    for case in reservation['anchors'].values():
        indices[case['task_index']].add(case['init_state_id'])
        hashes.update((case['state_row_sha256'], case['raw_float64_sha256']))
    evidence[str(earlier.RESERVATION)] = dict(sha256=sha(earlier.RESERVATION),
                                             scope='all regular reservations, layout attempts only')
    return seen, indices, hashes, evidence, planned, sorted(attempted)


def available_layouts(catalog, seen, recorded, hashes, coverage):
    choices = []
    for row in catalog:
        if row['category'] != capacity.LAYOUT or row['official_reshape_one_state'] != 'True':
            continue
        path = row['official_initial_states']
        if not Path(path).is_file() or not Path(row['bddl']).is_file():
            continue
        states = capacity.states(path, True)
        physical = state_id(states[0])
        if row['name'] in seen:
            hashes.add(physical)
            continue
        if physical not in hashes:
            choices.append(capacity.earlier.specification(case_record(row, 0, states, recorded), states))
    choices = [c for c in choices if c['raw_float64_sha256'] not in hashes]
    arenas = {index: root for root, members in assets.arena_roots(choices).items() for index in members}
    object_paths = object_asset_paths(assets.VENDOR / 'envs/objects/custom_objects.py')
    result = defaultdict(list)
    for case in choices:
        kinds = ast.literal_eval(coverage[case['name']]['custom_object_categories'])
        roots = {str(Path(object_paths[kind]).relative_to('assets')) for kind in kinds}
        roots.add(arenas[case['official_id']])
        result[case['task_index']].append((case, tuple(sorted(roots))))
    return result


def reserve():
    import torch

    torch.set_num_threads(1)
    assert not LOCK.exists() and not EXPOSURE.exists()
    catalog = camera.read_catalog()
    names, indices, hashes, evidence, planned, attempted = audited_exposure(catalog)
    reference = read(camera.FORMAL)
    assert reference['plus_training_inputs'] == 0
    formal = reference['records']
    camera_reservation = read(camera.LOCK)
    protected = [v['case'] for v in formal.values()] + camera_reservation['clean'] + camera_reservation['camera']
    excluded = {row['case_id'] for row in protected}
    for row in protected:
        hashes.update((row['state_row_sha256'], row['raw_float64_sha256']))
        if row['category'] != capacity.LAYOUT:
            indices[row['task_index']].add(row['init_state_id'])
        if row.get('name'):
            names.add(row['name'])
    coverage_path = capacity.earlier.ASSET_COVERAGE
    with coverage_path.open(newline='') as stream:
        coverage = {row['name']: row for row in csv.DictReader(stream)}
    layouts = available_layouts(catalog, names, names | planned, hashes, coverage)
    regular = defaultdict(list)
    for row in catalog:
        category = row['category']
        if (category in capacity.GROUPS and category != capacity.LAYOUT
                and row['base_state_shortcut_matches_official'] == 'True'
                and Path(row['bddl']).is_file() and Path(row['official_initial_states']).is_file()):
            regular[int(row['base_task_index']), category].append(row)

    cases, roots, assets_needed, taken, report = [], set(), set(), set(), {}
    for task in range(10):
        template = next(row['case'] for row in formal.values() if row['case']['task_index'] == task and row['case']['category'] == 'Clean')
        anchors, states, available = reserve_anchors(task, template, indices[task], hashes, taken)
        cases.extend(anchors)
        report[task] = {'clean_starts_available': available, 'unseen_layout_states_available': len(layouts[task])}
        for category in capacity.GROUPS:
            if category == capacity.LAYOUT:
                for slot, target in enumerate(DIFFICULTIES):
                    usable = [(c, dependencies) for c, dependencies in layouts[task]
                              if c['raw_float64_sha256'] not in taken]
                    assert usable, (task, category, slot)
                    case, dependencies = min(usable, key=lambda item: (
                        len(set(missing_for(item[1])) - assets_needed), abs(item[0]['difficulty'] - target),
                        digest([TAG, task, target, item[0]['name']])))
                    taken.add(case['raw_float64_sha256'])
                    assets_needed.update(missing_for(dependencies))
                    roots.update(dependencies)
                    cases.append(case)
                continue
            candidates = [r for r in regular[task, category] if r['official_initial_states'] == template['state_path']]
            for anchor, target in zip(anchors, DIFFICULTIES, strict=True):
                assert candidates, (task, category)
                chosen = min(candidates, key=lambda r: (r['name'] in names, abs(int(r['difficulty_level']) - target),
                                                        digest([TAG, task, target, r['name']])))
                candidates.remove(chosen)
                case = capacity.earlier.specification(case_record(chosen, anchor['init_state_id'], states, names), states)
                assert case['raw_float64_sha256'] == anchor['raw_float64_sha256']
                cases.append(dict(case, clean_pair=anchor['case_id']))
    count = Counter((case['task_index'], case['category']) for case in cases)
    assert count == {(t, g): len(DIFFICULTIES) for t in range(10) for g in ('Clean', *capacity.GROUPS)}
    assert len(cases) == len({c['case_id'] for c in cases}) == 320 and len(taken) == 80
    assert not {c['case_id'] for c in cases} & excluded
    roots.update(assets.arena_roots(cases))
    needed = missing_for(tuple(sorted(roots)))
    write(EXPOSURE, dict(sources=evidence, metadata_files=len(evidence), recorded_variants=len(names | planned),
                         recorded_hashes=len(hashes), per_task_capacity=report, scoring_outcomes_used=0,
                         prior_layout_reserve_attempts_checked=attempted))
    paths = (Path(__file__), camera.FORMAL, camera.LOCK, coverage_path, capacity.earlier.INVENTORY,
             Path(camera.__file__), Path(assets.__file__), HERE / 'broad_confirmation_protocol.md', EXPOSURE)
    repeated = Counter(case['category'] for case in cases if case.get('official_name_in_recorded_sources'))
    write(LOCK, dict(sources={str(p): sha(p) for p in paths}, cases=cases, asset_roots=sorted(roots),
                     missing_local_asset_roots_or_children=needed, seen_variant_names_by_category=repeated,
                     distinct_raw_initial_states=len(taken), policy_arms=['native', 'router'], training_order=0,
                     checkpoint=reference['checkpoint'], planned_scored_rollouts=640, scored_rollouts=0,
                     plus_training_inputs=0, scoring_outcomes_used=0, reset_verified=False))
    print('Reserved', len(cases), 'Long cases, unique raw states', len(taken), 'repeated names', repeated,
          'missing local asset dependencies', len(needed), flush=True)


if __name__ == '__main__':
    reserve()
