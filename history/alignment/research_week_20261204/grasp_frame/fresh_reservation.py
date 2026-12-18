"""Seal a balanced independent official Long panel without consulting scores."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
from unittest.mock import patch

from evaluation_exposure.heldout_candidates import case_record
from v33.common import digest

from ..camera_geometry_gate import landmark_camera_reservation as camera
from ..heldout_reporting import confirmatory_capacity as capacity
from ..heldout_reporting import reserve_broad_confirmation as broad


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'fresh_reservation.json'
TAG = 'official-long-grasp-frame-heldout'
DIFFICULTIES = (2, 4)


def protect(cases, names, indices, hashes):
    for c in cases:
        if c.get('name'):
            names.add(c['name'])
        if c['category'] != capacity.LAYOUT:
            indices[c['task_index']].add(c['init_state_id'])
        hashes.update((c['state_row_sha256'], c['raw_float64_sha256']))


def reserve():
    import torch

    torch.set_num_threads(1)
    ready = HERE / 'fresh_layout_assets_verified.json'
    installation = broad.read(ready)
    assert installation['policy_rollouts'] == installation['plus_training_inputs'] == 0
    layout_plan = HERE / 'fresh_layout_asset_plan.json'
    layout_plan_sha = broad.sha(layout_plan)
    plan = broad.read(layout_plan)
    assert installation['plan'] == layout_plan_sha
    assert plan['scores_used'] == plan['policy_rollouts'] == plan['plus_training_inputs'] == 0
    catalog = camera.read_catalog()
    exposure_sources = capacity.earlier.exposure_sources

    def prior_sources():
        # The current panel's asset inventory lists cases before any execution.
        return [p for p in exposure_sources() if p != layout_plan]

    with patch.object(capacity.earlier, 'exposure_sources', prior_sources):
        seen, used_indexes, used_hashes, exposure, planned, _ = broad.audited_exposure(catalog)
    parent = broad.read(broad.LOCK)
    assert parent['scoring_outcomes_used'] == 0 and len(parent['cases']) == 320
    prior = {c['case_id'] for c in parent['cases']}
    protect(parent['cases'], seen, used_indexes, used_hashes)
    formal = broad.read(camera.FORMAL)
    camera_fixed = broad.read(camera.LOCK)
    prior_controls = [r['case'] for r in formal['records'].values()] + camera_fixed['clean'] + camera_fixed['camera']
    protect(prior_controls, seen, used_indexes, used_hashes)
    prior.update(c['case_id'] for c in prior_controls)
    coverage = capacity.earlier.ASSET_COVERAGE
    with coverage.open(newline='') as f:
        mapping = {r['name']: r for r in csv.DictReader(f)}
    layout = broad.available_layouts(catalog, seen, seen | planned, used_hashes, mapping)
    regular = defaultdict(list)
    for row in catalog:
        category = row['category']
        if (category in capacity.GROUPS and category != capacity.LAYOUT
                and row['base_state_shortcut_matches_official'] == 'True'
                and Path(row['bddl']).is_file() and Path(row['official_initial_states']).is_file()):
            regular[int(row['base_task_index']), category].append(row)
    selected, taken = [], set()
    for task in range(10):
        template = next(r for r in parent['cases'] if r['task_index'] == task and r['category'] == 'Clean')
        with patch.multiple(broad, DIFFICULTIES=DIFFICULTIES, TAG=TAG):
            anchors, source, _ = broad.reserve_anchors(task, template, used_indexes[task], used_hashes, taken)
        selected.extend(anchors)
        for group in capacity.GROUPS:
            if group == capacity.LAYOUT:
                usable = [c for c, roots in layout[task] if not broad.missing_for(roots)]
                for difficulty in DIFFICULTIES:
                    options = [c for c in usable if c['raw_float64_sha256'] not in taken]
                    assert options, (task, difficulty, len(usable))
                    chosen = min(options, key=lambda c: (abs(c['difficulty']-difficulty), digest([TAG, task, c['name']])))
                    taken.add(chosen['raw_float64_sha256'])
                    selected.append(chosen)
                continue
            options = [r for r in regular[task, group] if r['official_initial_states'] == template['state_path']]
            for anchor, difficulty in zip(anchors, DIFFICULTIES, strict=True):
                chosen = min(options, key=lambda r: (r['name'] in seen, abs(int(r['difficulty_level'])-difficulty),
                                                    digest([TAG, task, r['name']])))
                options.remove(chosen)
                spec = capacity.earlier.specification(case_record(chosen, anchor['init_state_id'], source, seen), source)
                assert spec['raw_float64_sha256'] == anchor['raw_float64_sha256']
                selected.append(dict(spec, clean_pair=anchor['case_id']))
    ids = {r['case_id'] for r in selected}
    assert len(ids) == len(selected) == 160 and len(taken) == 40 and not ids & prior
    assert not taken & used_hashes
    assert Counter((c['task_index'], c['category']) for c in selected) == {
        (task,g):2 for task in range(10) for g in ('Clean', *capacity.GROUPS)}
    repeat = Counter(r['category'] for r in selected if r.get('official_name_in_recorded_sources'))
    sources = (Path(__file__), ready, layout_plan, broad.LOCK, camera.FORMAL, camera.LOCK, coverage)
    broad.write(OUTPUT, dict(sources={str(p): broad.sha(p) for p in sources}, records=selected,
        audit_exposure=exposure, previously_used_case_ids_checked=len(prior), independent_raw_states=len(taken),
        current_asset_inventory=dict(path=str(layout_plan), sha256=layout_plan_sha, excluded_from_prior_exposure=True,
                                     policy_rollouts=0, scores_used=0),
        reused_variant_names=dict(repeat), policy_rollouts=0, plus_training_inputs=0, scoring_outcomes_used=0,
        checkpoint=parent['checkpoint'], reset_verified=False))
    print('Sealed', len(selected), 'official Long cases on', len(taken), 'unused raw states', flush=True)


if __name__ == '__main__':
    reserve()
