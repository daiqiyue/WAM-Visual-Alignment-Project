"""Audit sealed Long asset compatibility without creating a trial or reading scores."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
from pathlib import Path
import re

import torch

from v33.common import digest
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .fresh_panel_plan import HERE, LOCK, checked_lock


AUDIT = HERE/'extended_compatibility.json'
SEALED = panel.ALIGN/'evaluation_exposure/heldout_environment_candidates.json'
RECEIPT = panel.W/'heldout_reporting/receipt.json'
FLAGS = RECEIPT.with_name('case_flags.csv')
PLUS = panel.ALIGN/'vendor/LIBERO-plus/libero/libero'
CLEAN = panel.ALIGN.parent/'phase1/vendor/LIBERO/libero/libero'


@lru_cache(maxsize=None)
def read_states(path, layout=False):
    value = torch.as_tensor(torch.load(path,map_location='cpu',weights_only=False))
    states = value.reshape(1,-1) if layout else value
    assert states.ndim == 2 and torch.isfinite(states).all()
    return states


@lru_cache(maxsize=None)
def checksum(path):
    return panel.sha(path)


def classify(row, names, routing_model_ids):
    category = row['category']
    task = row['task']
    row_id = row['init_state_id']
    layout = row.get('state_resolution') == 'variant_layout'
    state, bddl = Path(row['state_path']), Path(row['bddl'])
    assert checksum(state) == row['state_file_sha256'] and checksum(bddl) == row['bddl_sha256']
    physical = read_states(state,layout)[row_id]
    assert digest(physical.tolist()) == row['state_row_sha256']
    package = CLEAN if category == 'Clean' else PLUS
    loader_state = package/'init_files/libero_10'/f'{task}.pruned_init'
    if category == 'Clean':
        loader_bddl = package/'bddl_files/libero_10'/f'{task}.bddl'
    else:
        filename = row['name'].split('_view_')[0]
        loader_bddl = package/'bddl_files/libero_10'/f'{filename}.bddl'
    instruction = re.search(r'\(:language\s+(.*?)\)',loader_bddl.read_text()).group(1)
    loader_row = read_states(loader_state)[row_id]
    task_key = names.get(instruction)
    correct_state = bool(torch.equal(loader_row,physical))
    correct_bddl = checksum(loader_bddl) == row['bddl_sha256']
    known_instruction = task_key is not None and str(task_key) in routing_model_ids
    issues = []
    if not correct_state:
        issues.append('current evaluator loads a different physical row')
    if not correct_bddl:
        issues.append('current evaluator uses a different BDDL asset')
    if not known_instruction:
        issues.append('instruction not indexed by the frozen appearance and retrieval models')
    return dict(category=category,task=row['task_index'],variant=row.get('official_id','clean'),
                init_state_id=row_id,state_width=len(physical),loader_state=str(loader_state),
                state_row_matches=correct_state,bddl_matches=correct_bddl,
                frozen_instruction_key=task_key,issues=issues)


def main():
    assert not AUDIT.exists()
    panel_lock = checked_lock()
    receipt, candidate = panel.read(RECEIPT),panel.read(SEALED)
    assert receipt['sources'][str(SEALED)] == checksum(SEALED)
    assert receipt['flags_sha256'] == checksum(FLAGS)
    assert not candidate['policy_rollouts'] and not candidate['scores_used_to_select']
    assert not receipt['candidate_policies_scored_by_analysis']
    with FLAGS.open(newline='') as stream:
        exposure = {int(r['official_id']):r for r in csv.DictReader(stream)}
    assert len(exposure) == 140 and len(candidate['clean']) == 20
    names = panel.read(Path(panel_lock['instruction_map']))['instruction_map']
    routing_model_ids = set(panel.read(Path(panel_lock['weights']))['models'])
    rows, categories = [], defaultdict(Counter)
    for case in (*candidate['clean'],*candidate['ood']):
        row = classify(case,names,routing_model_ids)
        if row['variant'] != 'clean':
            flag = exposure[row['variant']]
            assert flag['environment'] == case['name'] and int(flag['init']) == case['init_state_id']
            row['no_known_name_overlap'] = flag['no_known_name_overlap'] == 'True'
        rows.append(row)
        scope = categories[row['category']]
        scope['cases'] += 1
        scope['contract_compatible'] += not row['issues']
        scope['without_known_name_overlap'] += row.get('no_known_name_overlap',False)
        scope.update(row['issues'])
    assert len(rows) == 160 and all(group['cases'] == 20 for group in categories.values())
    result = dict(scope='CPU-only sealed-candidate runtime compatibility',policy_rollouts=0,
                  candidate_scoring=False,new_data_for_training=False,
                  source={str(p):checksum(p) for p in (Path(__file__),LOCK,SEALED,RECEIPT,FLAGS)},
                  categories=categories,cases=rows)
    panel.write(AUDIT,result)
    for category,summary in sorted(categories.items()):
        print(category,dict(summary),flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
