"""Lock official cases using recorded exposure and asset metadata."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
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
KEY = re.compile(r'(?<![A-Za-z0-9])(?:plus_long_|plus_)(\d+)_i(\d+)(?!\d)')
CLEAN_KEY = re.compile(r'clean_t(\d{2})_i(\d{1,2})(?!\d)')
HASH_KEYS = ('state_row_sha256', 'raw_float64_sha256', 'official_raw_state_sha256', 'raw_sha256')
HASH_PATTERN = re.compile(r'"(?:' + '|'.join(HASH_KEYS) + r')"\s*:\s*"([0-9a-f]{64})"')
STATE_KEYS = ('init_state_id', 'init_state_index', 'initial_state_id', 'init')
ROW_FIELDS = re.compile(r'"(?:task_index|base_task_index|task|case_id|case|official_id)"\s*:')
RESERVATION_CATALOG = ALIGN / 'evaluation_reservation_20261115'


def exposure_sources():
    patterns = ('*lock.json', '*manifest.json', '*protocol*.json', '*candidates.json', '*plan.json',
                'rollouts.csv', 'paired_cases.csv', '*by_case*.csv', 'resets.jsonl')
    command = ['rg', '--files', '--no-ignore']
    for pattern in (*patterns, '!**/vendor/**', '!**/env_overlay/**', '!**/__pycache__/**',
                    '!**/sample_assets/**', '!**/asset_catalog/**', '!**/independent_registration/**'):
        command.extend(('-g', pattern))
    command.append(str(ALIGN))
    files = {Path(path) for path in subprocess.check_output(command, text=True).splitlines()}
    files.update(sources())
    return sorted(path for path in files if path.is_file() and not path.is_relative_to(HERE))


def evidence_text(path, raw):
    if path.parent == RESERVATION_CATALOG and path.name.startswith('reservation_manifest'):
        inventory = json.loads(raw)
        assert inventory['new_policy_rollouts'] == 0
        return json.dumps([row for row in inventory['plus_cases'] if row['known_protocol_exposure']]), 'known_exposure_flags_only'
    return raw, 'run_or_planning_record'


def numbered_rows(value, task_by_name, task_by_id, used):
    if isinstance(value, dict):
        index = next((value[key] for key in STATE_KEYS if key in value), None)
        if str(index).isdigit() and 0 <= int(index) < 50:
            task = next((value[key] for key in ('task_index', 'base_task_index', 'task') if key in value), None)
            name = next((value[key] for key in ('name', 'task', 'base_task_name') if isinstance(value.get(key), str)), '')
            official = str(value.get('official_id', ''))
            suite = str(value.get('suite', '')).lower()
            if name in task_by_name:
                used[task_by_name[name]].add(int(index))
            elif official.isdigit() and int(official) in task_by_id:
                used[task_by_id[int(official)]].add(int(index))
            elif suite not in ('libero_object', 'libero_goal', 'libero_spatial', 'libero_90'):
                if str(task).isdigit() and 0 <= int(task) < 10:
                    used[int(task)].add(int(index))
        for item in value.values():
            if isinstance(item, (dict, list)):
                numbered_rows(item, task_by_name, task_by_id, used)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                numbered_rows(item, task_by_name, task_by_id, used)


def seen_variants(files, names_by_id, task_by_name, task_by_id):
    catalog = set(names_by_id.values())
    prefixes = {name.split('_', 1)[0] for name in catalog}
    named = re.compile(r'(?<![A-Za-z0-9_])(?:' +
                       '|'.join(re.escape(prefix) for prefix in sorted(prefixes)) +
                       r')_[A-Za-z0-9_]+')
    seen, hashes, evidence = set(), set(), {}
    indices = defaultdict(set)
    for count, path in enumerate(files, 1):
        payload = path.read_bytes()
        raw, scope = evidence_text(path, payload.decode(errors='replace'))
        names = catalog.intersection(named.findall(raw))
        for token in KEY.finditer(raw):
            official, initial = token.groups()
            if int(official) in names_by_id:
                names.add(names_by_id[int(official)])
                indices[task_by_id[int(official)]].add(int(initial))
        for task, initial in CLEAN_KEY.findall(raw):
            indices[int(task)].add(int(initial))
        hashes.update(HASH_PATTERN.findall(raw))
        structured = True
        try:
            if any(f'"{key}"' in raw for key in STATE_KEYS) and ROW_FIELDS.search(raw):
                if path.suffix == '.json':
                    numbered_rows(json.loads(raw), task_by_name, task_by_id, indices)
                elif path.suffix == '.jsonl':
                    for line in raw.splitlines():
                        if line.strip():
                            numbered_rows(json.loads(line), task_by_name, task_by_id, indices)
            elif path.suffix == '.csv':
                for row in csv.DictReader(raw.splitlines()):
                    numbered_rows(row, task_by_name, task_by_id, indices)
        except (json.JSONDecodeError, csv.Error):
            structured = False
        evidence[str(path)] = dict(sha256=sha256(payload).hexdigest(), matched_names=len(names),
                                   scope=scope, structured_available=structured)
        seen.update(names)
        if count % 500 == 0:
            print('Audited', count, 'of', len(files), 'metadata files', flush=True)
    return seen, indices, hashes, evidence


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
    task_by_id = {int(row['official_id']): int(row['base_task_index']) for row in rows}
    task_by_name = {row[key]: int(row['base_task_index']) for row in rows for key in ('name', 'base_task_name')}
    seen, indices, hashes, evidence = seen_variants(exposure_sources(), names_by_id, task_by_name, task_by_id)
    write(MANIFEST, dict(sources=evidence, recorded_variant_names=sorted(seen),
                         inferred_indices_by_task={task: sorted(numbers) for task, numbers in sorted(indices.items())},
                         recorded_state_hashes=len(hashes),
                         scope='Recorded lock, protocol, plan, reservation and rollout files plus root historical cases. '
                               'Exact name, case ID, state hashes and task-specific initializations are screened. '
                               'Asset inventories are excluded. Catalog reservations count only their flagged exposure.'))
    assert len(evidence) >= 100 and len(seen) < len(rows), len(seen)
    prior = protocol.checked()
    used = set(read(CAPACITY)['excluded_index_numbers'])
    initial_rows = {}
    alternatives, anchors, by_difficulty, limited_variants = {}, {}, defaultdict(list), []
    history = {(case['task_index'], case['init_state_id']): case for case in prior['cases'] if case['category'] == 'Clean'}
    for case in prior['cases']:
        if case['category'] in CATEGORIES[1:]:
            by_difficulty[case['task_index'], case['category']].append(case['difficulty'])
    by_cell = defaultdict(list)
    for row in rows:
        if row['category'] not in CATEGORIES[1:]:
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
        excluded = indices[task] | used
        old_hashes = {digest(state[index].tolist()) for index in excluded if index < len(state)} | hashes
        unused = [index for index in range(len(state)) if index not in excluded and
                  digest(state[index].tolist()) not in old_hashes and
                  digest_array(np.array(state[index], dtype=np.float64, copy=True)) not in old_hashes]
        unused.sort(key=lambda index: digest([ORDER, task, index]))
        initial_rows[task] = unused[:2]
        assert len(initial_rows[task]) == 2, (task, len(unused), sorted(excluded))
        current_hashes = {digest(state[index].tolist()) for index in initial_rows[task]}
        assert len(current_hashes) == 2 and not current_hashes & old_hashes
        for replicate, index in enumerate(initial_rows[task]):
            anchor = {key: oldest[key] for key in ('category', 'task_index', 'task', 'seed', 'state_path',
                                                    'state_file_sha256', 'state_width', 'bddl', 'bddl_sha256')}
            anchor.update(init_state_id=index, state_row_sha256=digest(state[index].tolist()))
            anchors[f'{task:02d}-{replicate}'] = specification(anchor, state)
        for category in CATEGORIES[1:]:
            candidates = by_cell[task, category]
            remaining = [row for row in candidates if row['name'] not in seen]
            if len(remaining) < 2:
                assert category != 'Objects Layout', 'Layout requires an unseen variant as well as an unseen state'
                limited_variants.append(dict(task=task, category=category, unseen=len(remaining), usable=len(candidates)))
                remaining = candidates.copy()
            target = sorted(by_difficulty[task, category])
            assert len(target) == 2 and len(remaining) >= 2, (task, category, len(remaining))
            selected = [[], []]
            for rank in range(min(8, len(remaining))):
                replicate = rank % 2
                best = min(remaining, key=lambda row: (row['name'] in seen, abs(int(row['difficulty_level']) - target[replicate]),
                                                      digest([ORDER, task, category, replicate, row['name']])))
                remaining.remove(best)
                candidate_index = initial_rows[task][replicate]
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
    write(RESERVATION, dict(sources={str(path): sha(path) for path in
                                    (Path(__file__), HERE / 'protocol.md', INVENTORY, ASSET_COVERAGE,
                                     protocol.PLAN, MANIFEST, CAPACITY)},
                            variant_coverage_exceptions=limited_variants, states=initial_rows, anchors=anchors,
                            alternatives=alternatives, categories=list(CATEGORIES), arms=list(ARMS), orders=[0, 1, 2],
                            cases=140, plus_training_inputs=0, prior_policy_scores_used_for_selection=False))
    print('Reserved', len(anchors), '+', len(alternatives), 'starts; index', initial_rows,
          'exposure sources', len(evidence), 'seen names', len(seen), flush=True)


if __name__ == '__main__':
    reserve()
