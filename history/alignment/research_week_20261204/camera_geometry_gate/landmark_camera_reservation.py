"""Reserve physically new Long camera starts before reading current study outcomes."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from evaluation_exposure.heldout_candidates import case_record, state_rows
from evaluation_exposure.smoke_layout_reset import digest_array
from research_week_20261204.independent_registration import reserve as earlier
from v33.common import digest
from .qualify import HERE, read, sha, write
from .reserve_camera_panel import language


LOCK = HERE/'landmark_camera_reservation.json'
EXPOSURE = HERE/'landmark_camera_reservation_exposure.json'
CAMERA = 'Camera Viewpoints'
TAG = 'landmark_repair_long_camera_confirmation_v1'
WEEK = HERE.parent
FORMAL = WEEK/'heldout_reporting/confirmation_policy_lock.json'
CAPACITY = WEEK/'heldout_reporting/post_route_capacity_after_assets.json'
CAMERA_BASE = HERE/'camera_followup_candidates.json'
REPAIR_STUDY = HERE/'landmark_repair_camera_lock.json'


def read_catalog():
    with earlier.INVENTORY.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows)==len({row['official_id'] for row in rows})==2519
    return rows


def exposure(rows):
    names_by_id = {int(row['official_id']):row['name'] for row in rows}
    task_by_id = {int(row['official_id']):int(row['base_task_index']) for row in rows}
    task_by_name = {row[key]:int(row['base_task_index']) for row in rows for key in ('name','base_task_name')}
    files = set(earlier.exposure_sources())
    # The common scanner excludes its own study's directory because that study
    # was originally being reserved. Its actual locks now count as exposure.
    files.update((earlier.RESERVATION,earlier.HERE/'execution.json',FORMAL,CAMERA_BASE,REPAIR_STUDY))
    names, indices, hashes, evidence = earlier.seen_variants(sorted(files),names_by_id,task_by_name,task_by_id)
    assert len(evidence)>=100 and len(names)<len(rows)
    return names,indices,hashes,evidence


def next_anchors(task, records, capacity, blocked_ids, blocked_hashes, chosen_hashes):
    first = next(row for row in records.values() if row['case']['category']=='Clean' and row['case']['task_index']==task)['case']
    saved = capacity['remaining_regular_indices'][str(task)]
    assert first['state_path']==saved['state_file']
    states = state_rows(Path(first['state_path']),False)
    available = []
    for i in saved['indices']:
        assert 0<=i<len(states)
        if i in blocked_ids:
            continue
        row, physical = digest(states[i].tolist()),digest_array(np.array(states[i],dtype=np.float64,copy=True))
        if row in blocked_hashes or physical in blocked_hashes or physical in chosen_hashes:
            continue
        available.append((i,row,physical))
    selected = sorted(available,key=lambda v:digest([TAG,'physical',task,v[0]]))[:2]
    assert len(selected)==2 and len({r[2] for r in selected})==2, (task,len(available))
    anchors = []
    fixed = {k:first[k] for k in ('category','task_index','task','seed','state_path','state_file_sha256',
                                  'state_width','bddl','bddl_sha256')}
    assert sha(Path(first['state_path']))==first['state_file_sha256'] and sha(Path(first['bddl']))==first['bddl_sha256']
    for i,row,physical in selected:
        anchor = earlier.specification(dict(fixed,init_state_id=i,state_row_sha256=row),states)
        assert anchor['raw_float64_sha256']==physical
        chosen_hashes.add(physical)
        anchors.append(anchor)
    return anchors,states,len(available)


def reserve():
    import torch

    torch.set_num_threads(1)
    assert not LOCK.exists() and not EXPOSURE.exists()
    rows = read_catalog()
    names, indices, hashes, evidence = exposure(rows)
    capacity, formal, view_base = map(read,(CAPACITY,FORMAL,CAMERA_BASE))
    assert formal['plus_training_inputs']==view_base['model_training_inputs']==0
    assert capacity['scores_used_for_selection']==capacity['scored_rollouts']==0
    old_cases = [v['case'] for v in formal['records'].values()]+view_base['clean']+view_base['camera']
    old_ids = {r['case_id'] for r in old_cases}
    for r in old_cases:
        hashes.update(r[k] for k in ('state_row_sha256','raw_float64_sha256') if k in r)
        if r['category']!='Objects Layout':
            indices[r['task_index']].add(r['init_state_id'])
        if r.get('name'):
            names.add(r['name'])

    pool = defaultdict(list)
    for row in rows:
        if (row['category']==CAMERA and row['base_state_shortcut_matches_official']=='True'
                and Path(row['bddl']).is_file() and Path(row['official_initial_states']).is_file()):
            pool[int(row['base_task_index'])].append(row)
    clean, shifted, chosen, availability = [], [], set(), {}
    for task in range(10):
        anchors, states, unused = next_anchors(task,formal['records'],capacity,indices[task],hashes,chosen)
        instruction = language(anchors[0]['bddl'])
        eligible = [r for r in pool[task] if r['official_initial_states']==anchors[0]['state_path']
                    and language(r['bddl'])==instruction]
        targets = sorted(r['difficulty'] for r in view_base['camera'] if r['task_index']==task)
        assert len(eligible)>=4 and len(targets)==4
        availability[str(task)] = dict(clean_indices=unused,eligible_names=len(eligible),unrecorded_names=sum(r['name'] not in names for r in eligible))
        chosen_variants = []
        remaining = eligible.copy()
        for slot,difficulty in enumerate(targets):
            row = min(remaining,key=lambda r: (r['name'] in names,abs(int(r['difficulty_level'])-difficulty),
                                               digest([TAG,'variant',task,slot,r['name']])))
            remaining.remove(row)
            anchor = anchors[slot%2]
            case = earlier.specification(case_record(row,anchor['init_state_id'],states,names),states)
            assert case['raw_float64_sha256']==anchor['raw_float64_sha256']
            assert case['state_row_sha256']==anchor['state_row_sha256'] and case['case_id'] not in old_ids
            chosen_variants.append(dict(case,clean_pair=anchor['case_id']))
        assert len({r['name'] for r in chosen_variants})==4
        clean.extend(anchors)
        shifted.extend(chosen_variants)
    assert len(clean)==len(chosen)==20 and len(shifted)==40 and len({r['case_id'] for r in clean+shifted})==60
    assert not {r['case_id'] for r in clean+shifted}&old_ids
    assert set(Counter(r['clean_pair'] for r in shifted).values())=={2}
    write(EXPOSURE,dict(sources=evidence,known_names=len(names),state_hashes=len(hashes),availability=availability,
                        selection_outcomes_read=0,camera_scores_read=0,plus_training_inputs=0))
    sources=(Path(__file__),HERE/'landmark_camera_reservation_protocol.md',earlier.INVENTORY,EXPOSURE,
             FORMAL,CAPACITY,CAMERA_BASE,REPAIR_STUDY)
    reused = sorted(r['case_id'] for r in shifted if r['official_name_in_recorded_sources'])
    write(LOCK,dict(sources={str(p):sha(p) for p in sources},clean=clean,camera=shifted,known_camera_names=reused,
                    independent_initial_states=len(chosen),candidate='frozen selective landmark repair',
                    selection_outcomes_read=0,scored_rollouts=0,model_training_inputs=0,reset_verified=False))
    print('Reserved camera confirmation',sha(LOCK),'physical starts',len(chosen),
          'camera cases',len(shifted),'previously recorded names',len(reused),flush=True)


if __name__=='__main__':
    reserve()
