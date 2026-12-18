"""Lock official cases using recorded exposure and asset metadata."""

from collections import defaultdict
import csv
from pathlib import Path
import re
import subprocess

import numpy as np

from evaluation_exposure.heldout_candidates import case_record, state_rows
from evaluation_exposure.inventory import ROOT, sources
from evaluation_exposure.smoke_layout_reset import digest_array
from expanded_plus import protocol
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from v33.common import digest


HERE = Path(__file__).resolve().parent
ALIGN = ROOT / 'alignment'
WEEK = HERE.parent
INVENTORY = ALIGN / 'evaluation_scope_20261115/long_variants_inventory.csv'
ASSET_COVERAGE = ALIGN / 'evaluation_exposure/layout_custom_asset_coverage.csv'
CAPACITY = WEEK / 'spatial_camera_registration/future_state_capacity.json'
RESERVATION = HERE / 'reservation.json'
MANIFEST = HERE / 'exposure_sources.json'
CATEGORIES = ('Clean', 'Background Textures', 'Camera Viewpoints', 'Light Conditions',
              'Objects Layout', 'Robot Initial States', 'Sensor Noise')
ORDER = 'registered_long_confirm_20261206'
ARMS = ('native', 'retrieval', 'router', 'registered')
KEY = re.compile(r'(?<![A-Za-z0-9])(?:plus_long_|plus_|clean_t\d{2}_i)(\d+)(?:_i(\d+))?(?!\d)')
INDICES = re.compile(r'"(?:init_state_id|init_state_index|initial_state_id|init)"\s*:\s*"?(\d{1,2})(?!\d)')


def exposure_sources():
    patterns = ('*lock.json', '*manifest.json', '*protocol*.json', '*candidates.json', '*plan.json',
                'rollouts.csv', 'paired_cases.csv', '*by_case*.csv', 'resets.jsonl')
    command = ['rg', '--files', '--no-ignore']
    for pattern in (*patterns, '!**/vendor/**', '!**/env_overlay/**', '!**/__pycache__/**',
                    '!**/sample_assets/**', '!**/independent_registration/**'):
        command.extend(('-g', pattern))
    command.append(str(ALIGN))
    files = {Path(path) for path in subprocess.check_output(command, text=True).splitlines()}
    files.update(sources())
    return sorted(path for path in files if path.is_file() and not path.is_relative_to(HERE))


def seen_variants(files, names_by_id):
    catalog = set(names_by_id.values())
    named = re.compile(r'(?<![A-Za-z0-9_])(?:' +
                       '|'.join(re.escape(name) for name in sorted(catalog, key=lambda x: (-len(x), x))) +
                       r')(?![A-Za-z0-9_])')
    seen, indices, evidence = set(), set(), {}
    for path in files:
        raw = path.read_text(errors='replace')
        names = set(named.findall(raw))
        for token in KEY.finditer(raw):
            official, initial = token.groups()
            if initial is not None:
                if int(official) in names_by_id:
                    names.add(names_by_id[int(official)])
                indices.add(int(initial))
            elif 'clean_t' in token[0]:
                indices.add(int(official))
        indices.update(int(value) for value in INDICES.findall(raw))
        evidence[str(path)] = dict(sha256=sha(path), matched_names=len(names))
        seen.update(names)
    return seen, indices, evidence


def specification(record, state):
    name = record.get('name', record['task'])
    flags = re.search(r'_initstate_(\d+)(?:_noise_(\d+))?$', name)
    robot = int(flags[1]) if flags else 0
    noise = int(flags[2]) if flags and flags[2] else 0
    assert bool(robot) == (record['category'] == 'Robot Initial States')
    assert bool(noise) == (record['category'] == 'Sensor Noise')
    virtual = Path(record['bddl']).with_name(name + '.bddl')
    return dict(record, case_id=protocol.case_id(record), virtual_bddl=str(virtual),
                expected_robot_variant=robot, expected_noise_code=noise,
                raw_float64_sha256=digest_array(np.array(state[record['init_state_id']], dtype=np.float64, copy=True)))


def reserve():
    import torch

    assert not RESERVATION.exists() and not MANIFEST.exists()
    torch.set_num_threads(1)
    with INVENTORY.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    with ASSET_COVERAGE.open(newline='') as stream:
        layout = {row['name'] for row in csv.DictReader(stream) if row['local_custom_object_files_complete'] == 'True'}
    names_by_id = {int(row['official_id']): row['name'] for row in rows}
    seen, indices, evidence = seen_variants(exposure_sources(), names_by_id)
    assert len(evidence) >= 100 and len(seen) < len(rows)
    prior = protocol.checked()
    used = set(read(CAPACITY)['excluded_index_numbers'])
    unused = sorted(set(read(CAPACITY)['common_regular_index_candidates']) - indices,
                    key=lambda index: digest([ORDER, index]))
    initial_rows = unused[:2]
    assert len(initial_rows) == 2 and not set(initial_rows) & used, (len(unused), sorted(indices))
    alternatives, anchors, by_difficulty = {}, {}, defaultdict(list)
    history = {(case['task_index'], case['init_state_id']): case for case in prior['cases'] if case['category'] == 'Clean'}
    for case in prior['cases']:
        if case['category'] in CATEGORIES[1:]:
            by_difficulty[case['task_index'], case['category']].append(case['difficulty'])
    by_cell = defaultdict(list)
    for row in rows:
        if row['category'] not in CATEGORIES[1:] or row['name'] in seen:
            continue
        if not Path(row['bddl']).is_file() or not Path(row['official_initial_states']).is_file():
            continue
        if row['category'] == 'Objects Layout':
            if row['name'] not in layout or row['official_reshape_one_state'] != 'True':
                continue
        elif row['base_state_shortcut_matches_official'] != 'True':
            continue
        by_cell[int(row['base_task_index']), row['category']].append(row)

    for task in range(10):
        oldest = next(case for (index, _), case in history.items() if index == task)
        path = Path(oldest['state_path'])
        state = state_rows(path, False)
        old_hashes = {digest(state[index].tolist()) for index in indices | used if index < len(state)}
        current_hashes = {digest(state[index].tolist()) for index in initial_rows}
        assert len(current_hashes) == 2 and not current_hashes & old_hashes
        for replicate, index in enumerate(initial_rows):
            anchor = {key: oldest[key] for key in ('category', 'task_index', 'task', 'seed', 'state_path',
                                                    'state_file_sha256', 'state_width', 'bddl', 'bddl_sha256')}
            anchor.update(init_state_id=index, state_row_sha256=digest(state[index].tolist()))
            anchors[f'{task:02d}-{replicate}'] = specification(anchor, state)
        for category in CATEGORIES[1:]:
            remaining = by_cell[task, category].copy()
            target = sorted(by_difficulty[task, category])
            assert len(target) == 2 and len(remaining) >= 2, (task, category, len(remaining))
            selected = [[], []]
            for rank in range(min(8, len(remaining))):
                replicate = rank % 2
                best = min(remaining, key=lambda row: (abs(int(row['difficulty_level']) - target[replicate]),
                                                      digest([ORDER, task, category, replicate, row['name']])))
                remaining.remove(best)
                candidate_index = initial_rows[replicate]
                candidate_state = state
                if category == 'Objects Layout':
                    candidate_index = 0
                    candidate_state = state_rows(Path(best['official_initial_states']), True)
                else:
                    assert str(path) == best['official_initial_states']
                selected[replicate].append(specification(case_record(best, candidate_index, candidate_state, seen), candidate_state))
            for replicate, pool in enumerate(selected):
                alternatives[f'{task:02d}-{replicate}|{category}'] = pool
    assert len(anchors) == 20 and len(alternatives) == 120
    assert all(alternatives.values())
    write(MANIFEST, dict(sources=evidence, recorded_variant_names=sorted(seen), inferred_global_index_numbers=sorted(indices),
                         scope='Recorded lock, protocol, plan, reservation and rollout files plus root historical cases. '
                               'Exact official names and case IDs are searched. Index reuse is excluded conservatively.'))
    write(RESERVATION, dict(sources={str(path): sha(path) for path in
                                    (Path(__file__), HERE / 'protocol.md', INVENTORY, ASSET_COVERAGE,
                                     protocol.PLAN, MANIFEST, CAPACITY)},
                            names_absent_from_scanned_evidence=True, states=initial_rows, anchors=anchors,
                            alternatives=alternatives, categories=list(CATEGORIES), arms=list(ARMS), orders=[0, 1, 2],
                            cases=140, plus_training_inputs=0, prior_policy_scores_used_for_selection=False))
    print('Reserved', len(anchors), '+', len(alternatives), 'starts; index', initial_rows,
          'exposure sources', len(evidence), 'seen names', len(seen), flush=True)


if __name__ == '__main__':
    reserve()
