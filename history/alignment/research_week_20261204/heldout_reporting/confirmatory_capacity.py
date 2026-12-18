"""Check whether a fresh task-balanced official Long comparison can still be reserved."""

from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from evaluation_exposure.heldout_candidates import case_record, state_rows
from evaluation_exposure.smoke_layout_reset import digest_array
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.independent_registration import reserve as earlier
from v33.common import digest


HERE = Path(__file__).resolve().parent
TAG = 'post_route_and_placement_confirmation_v1'
LAYOUT = 'Objects Layout'
LANGUAGE = 'Language Instructions'
GROUPS = (*earlier.CATEGORIES[1:], LANGUAGE)
OUTPUT = HERE / 'post_route_capacity.json'
SEALED = HERE / 'post_route_reservation.json'


@lru_cache(maxsize=None)
def states(path, layout=False):
    return state_rows(Path(path), layout)


def exposed_variants(rows, reservation, wide):
    by_id = {int(r['official_id']): r['name'] for r in rows}
    locations = {int(r['official_id']): int(r['base_task_index']) for r in rows}
    names = {r[k]: int(r['base_task_index']) for r in rows for k in ('name','base_task_name')}
    seen, old, hashes, scan = earlier.seen_variants(earlier.exposure_sources(), by_id, names, locations)

    def add(case):
        name = case.get('name')
        if name in names:
            seen.add(name)
        task = case['task_index']
        if case['category'] != LAYOUT:
            old[task].add(case['init_state_id'])
        hashes.update(case[k] for k in ('state_row_sha256', 'raw_float64_sha256') if k in case)

    for meta in wide['records'].values():
        add(meta['case'])
    for case in reservation['anchors'].values():
        add(case)
    for candidates in reservation['alternatives'].values():
        for case in candidates:
            add(case)
    return seen, old, hashes, scan


def main():
    import torch

    torch.set_num_threads(1)
    assert not OUTPUT.exists() and not SEALED.exists()
    paths = [earlier.INVENTORY, earlier.ASSET_COVERAGE, earlier.RESERVATION, earlier.HERE / 'execution.json', Path(__file__)]
    with paths[0].open(newline='') as f:
        rows = list(csv.DictReader(f))
    with paths[1].open(newline='') as f:
        layouts = {r['name'] for r in csv.DictReader(f) if r['local_custom_object_files_complete'] == 'True'}
    reservation, prior = read(paths[2]), read(paths[3])
    seen, indices, hashes, identity_scan = exposed_variants(rows, reservation, prior)
    by_cell = defaultdict(list)
    for row in rows:
        category = row['category']
        if category not in GROUPS:
            continue
        if not Path(row['bddl']).is_file() or not Path(row['official_initial_states']).is_file():
            continue
        if category == LAYOUT and (row['name'] not in layouts or row['name'] in seen
                                   or row['official_reshape_one_state'] != 'True'):
            continue
        if category != LAYOUT and row['base_state_shortcut_matches_official'] != 'True':
            continue
        by_cell[int(row['base_task_index']),category].append(row)

    anchors = {}
    selections = []
    objectives = {}
    rejected = []
    for task in range(10):
        reference = reservation['anchors'][f'{task:02d}-0']
        state = states(reference['state_path'])
        available = []
        distinct = set()
        for i,row in enumerate(state):
            row_hash = digest(row.tolist())
            physical = digest_array(np.array(row, dtype=np.float64, copy=True))
            if i not in indices[task] and row_hash not in hashes and physical not in hashes and physical not in distinct:
                available.append((i, row_hash))
                distinct.add(physical)
        available.sort(key=lambda x: digest([TAG,'state',task,x[0]]))
        objectives[str(task)] = dict(remaining_clean_physical_starts=len(available), categories={})
        if len(available) < 2:
            rejected.append(dict(task=task, category='Clean', eligible=len(available)))
        anchors[str(task)] = dict(indices=[i for i,_ in available], state_file=reference['state_path'])
        for i,h in available[:2]:
            keys = ('category','task_index','task','seed','state_path','state_file_sha256','state_width','bddl','bddl_sha256')
            clean = {k: reference[k] for k in keys}
            clean.update(init_state_id=i,state_row_sha256=h)
            selections.append(earlier.specification(clean,state))
        for category in GROUPS:
            candidates = by_cell[task,category].copy()
            if category == LAYOUT:
                accepted = []
                distinct = set()
                for r in candidates:
                    q = states(r['official_initial_states'],True)
                    row_hash, physical = digest(q[0].tolist()), digest_array(np.array(q[0],dtype=np.float64,copy=True))
                    if row_hash not in hashes and physical not in hashes and physical not in distinct:
                        accepted.append(r)
                        distinct.add(physical)
                candidates = accepted
            clean_count = sum(r['name'] not in seen for r in candidates)
            objectives[str(task)]['categories'][category] = dict(assets=len(candidates), unused_names=clean_count)
            targets = sorted(meta['case']['difficulty'] for meta in prior['records'].values()
                             if meta['case']['task_index'] == task and meta['case']['category'] == category)
            if category == LANGUAGE:
                targets = [2,4]
            assert len(targets) == 2
            if len(candidates)<2:
                rejected.append(dict(task=task, category=category, eligible=len(candidates)))
            for replicate,(i,_) in enumerate(available[:2]):
                if not candidates:
                    break
                r = min(candidates, key=lambda x: (x['name'] in seen,
                        abs(int(x['difficulty_level'])-targets[replicate]),
                        digest([TAG,task,category,replicate,x['name']])))
                candidates.remove(r)
                physical_state = state
                if category == LAYOUT:
                    i, physical_state = 0, states(r['official_initial_states'],True)
                else:
                    assert r['official_initial_states'] == reference['state_path']
                case = case_record(r,i,physical_state,seen)
                selections.append(earlier.specification(case,physical_state))
    base = dict(sources={str(p):sha(p) for p in paths}, exposure_files=identity_scan,
                recorded_variant_count=len(seen), candidates=objectives, remaining_regular_indices=anchors,
                asset_or_case_capacity_shortfalls=rejected, scores_used_for_selection=0, scored_rollouts=0)
    if not rejected:
        assert len(selections) == len({r['case_id'] for r in selections}) == 160
        write(SEALED, dict(base, cases=selections,
             scope='Reset-unopened. Original physically distinct initializations. Recorded names explicitly marked.',
             active_policy=None, plus_training_inputs=0))
    write(OUTPUT, dict(base, sealed=not rejected,
          exploratory_scope='Local official Long assets and recorded case exposure. No resets, rollout inputs or outcomes opened.'))
    print('Exposure metadata files',len(identity_scan),'recorded variant names',len(seen),
          'reserved',len(selections) if not rejected else 0,'shortfalls',rejected,flush=True)


if __name__ == '__main__':
    main()
