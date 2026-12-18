"""Select new Long candidates from official assets before any policy sees them."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import torch

from v33.common import digest, sha, write

from .inventory import DEVELOPMENT, OUT, REGISTRY, ROOT, matching_names, sources

INVENTORY = ROOT / 'alignment/evaluation_scope_20261115/long_variants_inventory.csv'
LAYOUT = OUT / 'layout_custom_asset_coverage.csv'
OUTPUT = OUT / 'heldout_environment_candidates.json'
INIT_KEYS = {'init_state_id', 'init_state_index', 'initial_state_id', 'init_state_ids'}


def init_ids(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in INIT_KEYS:
                for index in item if isinstance(item, list) else [item]:
                    if isinstance(index, (str, int)) and str(index).isdigit():
                        yield int(index)
            yield from init_ids(item)
    elif isinstance(value, list):
        for item in value:
            yield from init_ids(item)
    elif isinstance(value, str):
        result = re.fullmatch(r'(?:clean_)?init(?:_state)?_?(\d+)', value)
        if result:
            yield int(result[1])


def exposure(paths, names):
    old_names, old_indices = set(), set()
    for path in paths:
        old_names.update(matching_names(path, names))
        if path.suffix == '.csv':
            with path.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    old_indices.update(init_ids(row))
        else:
            old_indices.update(init_ids(json.loads(path.read_text())))
    return old_names, old_indices


def state_rows(path, layout):
    raw = torch.as_tensor(torch.load(path, map_location='cpu', weights_only=False))
    if layout:
        raw = raw.reshape(1, -1)
    assert raw.ndim == 2 and raw.shape[0] and raw.shape[1] and torch.isfinite(raw).all()
    return raw


def case_record(row, index, states, seen):
    bddl, init = Path(row['bddl']), Path(row['official_initial_states'])
    return dict(category=row['category'], task_index=int(row['base_task_index']), task=row['base_task_name'],
                official_id=int(row['official_id']), suite_index=int(row['suite_index']), name=row['name'],
                difficulty=int(row['difficulty_level']), init_state_id=index, seed=7,
                state_resolution='variant_layout' if row['official_reshape_one_state'] == 'True' else 'official_base',
                bddl=str(bddl), bddl_sha256=sha(bddl), state_path=str(init), state_file_sha256=sha(init),
                state_width=states.shape[1], state_row_sha256=digest(states[index].tolist()),
                official_name_in_recorded_sources=row['name'] in seen)


def main():
    torch.set_num_threads(1)
    registry = json.loads(REGISTRY.read_text())['libero_10']
    names = {row['name'] for row in registry}
    seen_paths = sources()
    seen, used = exposure(seen_paths, names)
    assert len(names) == 2519
    with INVENTORY.open(newline='') as stream:
        inventory = list(csv.DictReader(stream))
    assert {row['name'] for row in inventory} == names
    with LAYOUT.open(newline='') as stream:
        covered_layout = {row['name'] for row in csv.DictReader(stream)
                          if row['local_custom_object_files_complete'] == 'True'}
    tasks = [row['base_task_name'] for row in json.loads(DEVELOPMENT.read_text())['clean']]
    categories = sorted({row['category'] for row in inventory})
    assert len(tasks) == 10 and len(categories) == 7
    base = REGISTRY.parents[1]
    base_states = {task: state_rows(base / 'init_files/libero_10' / (task+'.pruned_init'), False) for task in tasks}
    maximum_common = min(state.shape[0] for state in base_states.values())
    new_ids = [i for i in range(9, maximum_common) if i not in used][:2]
    assert len(new_ids) == 2, (maximum_common, sorted(used))
    records = []
    clean = []
    for task_index, task in enumerate(tasks):
        init = base / 'init_files/libero_10' / (task+'.pruned_init')
        bddl = base / 'bddl_files/libero_10' / (task+'.bddl')
        assert bddl.is_file()
        for index in new_ids:
            clean.append(dict(task_index=task_index, task=task, category='Clean', seed=7,
                init_state_id=index, state_path=str(init), state_file_sha256=sha(init),
                state_row_sha256=digest(base_states[task][index].tolist()), bddl=str(bddl), bddl_sha256=sha(bddl)))
        for category in categories:
            is_layout = category == 'Objects Layout'
            candidates = [row for row in inventory if row['base_task_name'] == task and row['category'] == category
                          and Path(row['bddl']).is_file() and Path(row['official_initial_states']).is_file()
                          and (not is_layout or (row['name'] in covered_layout and row['name'] not in seen))]
            candidates.sort(key=lambda row: (row['name'] in seen, abs(int(row['difficulty_level'])-3),
                                             digest(['official_long_candidate_v1', row['name']])))
            assert len(candidates) >= 2, (task, category)
            for row, index in zip(candidates[:2], new_ids):
                if is_layout:
                    states, index = state_rows(Path(row['official_initial_states']), True), 0
                else:
                    assert Path(row['official_initial_states']) == init
                    assert row['base_state_shortcut_matches_official'] == 'True'
                    states = base_states[task]
                records.append(case_record(row, index, states, seen))
    assert len(records) == len({row['official_id'] for row in records}) == 140
    result = dict(status='locked_candidates_assets_loaded_simulator_not_qualified', clean=clean, ood=records,
        category_counts=dict(Counter(row['category'] for row in records)),
        scanned_eval_init_indices=sorted(used), common_regular_init_ids=new_ids,
        policy_rollouts=0, scores_used_to_select=False, sources={str(path.relative_to(ROOT)):sha(path)
                   for path in [*seen_paths, INVENTORY, LAYOUT, REGISTRY, Path(__file__)]},
        scope='Two candidates per Long task and category. Exposure claims refer only to scanned records. '
              'Variants with previously used names use a different recorded initialization index. '
              'No model or renderer has qualified these candidates.')
    result['identity_sha256'] = digest(result)
    assert not OUTPUT.exists(), 'Do not overwrite the locked selection.'
    write(OUTPUT, result)
    print(json.dumps({key: result[key] for key in ('category_counts', 'common_regular_init_ids', 'identity_sha256')}))
    print('Known names:', [row['name'] for row in records if row['official_name_in_recorded_sources']])


if __name__ == '__main__':
    main()
