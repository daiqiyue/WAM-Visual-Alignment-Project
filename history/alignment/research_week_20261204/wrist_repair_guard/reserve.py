"""Seal fresh original Long physical starts using recorded exposure metadata."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
from unittest.mock import patch

from evaluation_exposure.heldout_candidates import case_record
from v33.common import digest

from ..camera_geometry_gate import landmark_camera_reservation as camera
from ..first_grasp_confirmation import reserve as first
from ..grasp_frame.fresh_reservation import protect
from ..heldout_reporting import reserve_broad_confirmation as broad
from ..preclosure_reobserve.development import LOCK as DEVELOPMENT


HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'fresh_reservation.json'
CAPACITY = HERE/'fresh_capacity.json'
DIFFICULTIES = (1, 2, 4, 5)
TAG = 'wrist-guard-long-fresh-dec07-v1'


def reserve():
    import torch

    assert not OUTPUT.exists() and not CAPACITY.exists()
    torch.set_num_threads(1)
    catalog = camera.read_catalog()
    names, indexes, hashes, exposure, planned, _ = broad.audited_exposure(catalog)
    previous, sources = first.prior_panels()
    first_confirmation = first.OUTPUT
    wrist_confirmation = camera.HERE/'landmark_camera_confirmation_execution.json'
    first_cases = broad.read(first_confirmation)['records']
    wrist_cases = broad.read(wrist_confirmation)['cases']
    formal = broad.read(camera.FORMAL)
    development = [row['case'] for row in broad.read(DEVELOPMENT)['cases'].values()]
    protected = [*previous, *first_cases, *wrist_cases.values(),
                 *[row['case'] for row in formal['records'].values()], *development]
    protect(protected, names, indexes, hashes)
    old_case_ids = {row['case_id'] for row in protected}

    coverage_path = broad.capacity.earlier.ASSET_COVERAGE
    with coverage_path.open(newline='') as stream:
        coverage = {row['name']: row for row in csv.DictReader(stream)}
    layout = broad.capacity.LAYOUT
    regular_categories = tuple(c for c in broad.capacity.GROUPS if c != layout)
    assert len(regular_categories) == 6
    local_layout = broad.available_layouts(catalog, names, names | planned, hashes, coverage)
    layouts = {t: [row for row, roots in local_layout[t] if not broad.missing_for(roots)] for t in range(10)}
    regular = defaultdict(list)
    templates = {task: next(row for row in previous if row['task_index'] == task and row['category'] == 'Clean')
                 for task in range(10)}
    for row in catalog:
        task, category = int(row['base_task_index']), row['category']
        if (task in templates and category in regular_categories
                and row['base_state_shortcut_matches_official'] == 'True'
                and row['official_initial_states'] == templates[task]['state_path']
                and Path(row['bddl']).is_file()):
            regular[task, category].append(row)
    capacity = {}
    for task, template in templates.items():
        states = broad.capacity.states(template['state_path'])
        raw = {broad.state_id(state) for i,state in enumerate(states)
               if i not in indexes[task] and digest(state.tolist()) not in hashes}
        capacity[task] = dict(clean=len(raw - hashes), layouts=len(layouts[task]),
                              regular={category: len(regular[task, category]) for category in regular_categories})
    matched_count = min(len(DIFFICULTIES), *(row['clean'] for row in capacity.values()),
                        *(n for row in capacity.values() for n in row['regular'].values()))
    sources.extend([Path(__file__), HERE/'fresh_protocol.md', HERE/'RESERVE.sbatch', first_confirmation,
                    wrist_confirmation, camera.FORMAL, DEVELOPMENT, coverage_path, broad.capacity.earlier.INVENTORY])
    fingerprints = {str(path): broad.sha(path) for path in sources}
    broad.write(CAPACITY, dict(counts=capacity, matched_count=matched_count, sources=fingerprints,
                               exposure_sources=len(exposure), excluded_cases=len(old_case_ids),
                               scoring_outcomes_used=0, policy_rollouts=0, plus_training_inputs=0))
    assert matched_count >= 2, capacity
    difficulties = DIFFICULTIES[:matched_count]
    picked, records = set(), []
    for task, template in templates.items():
        with patch.multiple(broad, DIFFICULTIES=difficulties, TAG=TAG):
            anchors, states, _ = broad.reserve_anchors(task, template, indexes[task], hashes, picked)
        records.extend(anchors)
        for category in regular_categories:
            options = list(regular[task, category])
            for anchor, difficulty in zip(anchors, difficulties, strict=True):
                variant = min(options, key=lambda row: (row['name'] in names,
                    abs(int(row['difficulty_level'])-difficulty), digest([TAG, task, row['name']])))
                options.remove(variant)
                raw = case_record(variant, anchor['init_state_id'], states, names)
                row = broad.capacity.earlier.specification(raw, states)
                assert row['raw_float64_sha256'] == anchor['raw_float64_sha256']
                records.append(dict(row, clean_pair=anchor['case_id']))
        for difficulty in DIFFICULTIES:
            options = [row for row in layouts[task] if row['raw_float64_sha256'] not in picked]
            if not options:
                break
            row = min(options, key=lambda item: (abs(item['difficulty']-difficulty),
                                                 digest([TAG, task, item['name']])))
            picked.add(row['raw_float64_sha256'])
            records.append(row)
    ids = {row['case_id'] for row in records}
    assert len(ids) == len(records) and not ids & old_case_ids and not picked & hashes
    cells = Counter((r['task_index'], r['category']) for r in records)
    assert all(cells[t, c] == matched_count for t in range(10) for c in ('Clean', *regular_categories))
    names_reused = Counter(r['category'] for r in records if r.get('official_name_in_recorded_sources'))
    categories = Counter(r['category'] for r in records)
    broad.write(OUTPUT, dict(sources=fingerprints, capacity=broad.sha(CAPACITY), records=records,
          categories=categories, matched_per_task=matched_count, unique_physical_starts=len(picked),
          known_names_reused=names_reused, layout_count_by_task={t: cells[t,layout] for t in range(10)},
          policy_rollouts=0, scoring_outcomes_used=0, plus_training_inputs=0, reset_verified=False))
    print('Reserved fresh Long starts', dict(categories), 'new unique states', len(picked), flush=True)


if __name__ == '__main__':
    reserve()
