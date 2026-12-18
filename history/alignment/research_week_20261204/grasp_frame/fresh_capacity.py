"""Audit undisclosed Long starts with the existing benchmark assets."""

import csv
from collections import Counter
from pathlib import Path

from ..camera_geometry_gate import landmark_camera_reservation as camera
from ..heldout_reporting import reserve_broad_confirmation as earlier
from ..heldout_reporting import confirmatory_capacity as capacity


HERE = Path(__file__).resolve().parent


def run(out):
    import torch

    torch.set_num_threads(1)
    catalog = camera.read_catalog()
    names, indices, hashes, evidence, old_reservations, attempted = earlier.audited_exposure(catalog)
    broad = earlier.read(earlier.LOCK)
    assert len(broad['cases']) == 320 and broad['scoring_outcomes_used'] == 0
    for case in broad['cases']:
        if case.get('name'):
            names.add(case['name'])
        if case['category'] != capacity.LAYOUT:
            indices[case['task_index']].add(case['init_state_id'])
        hashes.update((case['state_row_sha256'], case['raw_float64_sha256']))
    evidence[str(earlier.LOCK)] = dict(sha256=earlier.sha(earlier.LOCK), scope='includes all prior broad starts')
    coverage_path = capacity.earlier.ASSET_COVERAGE
    with coverage_path.open(newline='') as f:
        coverage = {row['name']: row for row in csv.DictReader(f)}
    layouts = earlier.available_layouts(catalog, names, names | old_reservations, hashes, coverage)
    anchors = {case['task_index']: case for case in broad['cases'] if case['category'] == 'Clean'}
    counts, shortfalls = {}, {}
    for task, template in sorted(anchors.items()):
        fresh = 0
        for i, state in enumerate(capacity.states(template['state_path'])):
            if i not in indices[task] and earlier.state_id(state) not in hashes:
                fresh += 1
        new_layouts = [(case, roots) for case, roots in layouts[task] if case['raw_float64_sha256'] not in hashes]
        ready_layouts = [case for case, roots in new_layouts if not earlier.missing_for(roots)]
        if len(ready_layouts) < 2:
            shortfalls[str(task)] = [
                dict(case=case, roots=list(roots), missing=list(earlier.missing_for(roots)))
                for case, roots in new_layouts if earlier.missing_for(roots)
            ]
        regular = Counter()
        new_names = Counter()
        for row in catalog:
            category = row['category']
            if (category in capacity.GROUPS and category != capacity.LAYOUT
                and str(row['base_task_index']) == str(task) and row['base_state_shortcut_matches_official'] == 'True'
                and row['official_initial_states'] == template['state_path'] and Path(row['bddl']).is_file()):
                regular[category] += 1
                if row['name'] not in names:
                    new_names[category] += 1
        maximum = min(fresh, len(ready_layouts), *(regular[c] for c in capacity.GROUPS if c != capacity.LAYOUT))
        counts[str(task)] = dict(new_regular_raw_states=fresh, ready_new_layouts=len(ready_layouts),
                                new_layouts_with_existing_bddl=len(new_layouts), available_regular_variants=dict(regular),
                                unused_regular_variant_names=dict(new_names), balanced_starts_per_condition=maximum)
    common = min(value['balanced_starts_per_condition'] for value in counts.values())
    earlier.write(out, dict(task_counts=counts, common_starts_per_task_and_condition=common,
        same_distribution_case_capacity=common * 80, touched_scores=False, plus_training_inputs=0,
        policy_rollouts=0, old_layout_attempts_seen=len(attempted), exposure_evidence=evidence,
        layout_shortfall_dependencies=shortfalls,
        scope='All ten official Long tasks, clean and seven categories. Shared local assets only. No cases selected.'))
    print('Asset-ready fresh balanced full-Long cases', common * 80, 'starts per task/condition', common, flush=True)


if __name__ == '__main__':
    import sys
    run(Path(sys.argv[1]))
