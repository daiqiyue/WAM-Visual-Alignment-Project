"""Reserve a camera-focused Long comparison by asset availability and prior exposure."""

from collections import defaultdict
import csv
from pathlib import Path
import re

from evaluation_exposure.heldout_candidates import case_record, exposure, state_rows
from v33.common import digest
from .qualify import ALIGN, HERE, read, sha, write


def language(path):
    return re.search(r'\(:language\s+([^)]*)\)', Path(path).read_text()).group(1)


def choose(records, count):
    by_difficulty = defaultdict(list)
    for row in records:
        by_difficulty[int(row['difficulty_level'])].append(row)
    for group in by_difficulty.values():
        group.sort(key=lambda row: digest(['clean_camera_holdout_v1', row['name']]))
    selected = []
    for rank in range(max(map(len, by_difficulty.values()))):
        for level in sorted(by_difficulty):
            if rank < len(by_difficulty[level]):
                selected.append(by_difficulty[level][rank])
                if len(selected) == count:
                    return selected
    raise ValueError('Insufficient camera variants')


def main():
    inventory = ALIGN / 'evaluation_scope_20261115/long_variants_inventory.csv'
    audit_path = HERE / 'holdout_capacity.json'
    audit = read(audit_path)
    assert sha(inventory) == audit['inventory']
    reservation_path = ALIGN / 'evaluation_reservation_20261115/reservation_manifest_reconciled.json'
    reservation = read(reservation_path)
    files = [Path(name) for name in audit['scanned']]
    assert all(sha(path) == audit['scanned'][str(path)]['sha256'] for path in files)
    with inventory.open(newline='') as handle:
        variants = list(csv.DictReader(handle))
    names, used = exposure([path for path in files if path != reservation_path], {row['name'] for row in variants})
    names.update(row['name'] for row in reservation['plus_cases'] if row['known_protocol_exposure'])
    assert len(names) == audit['excluded_recorded_names']
    pools = defaultdict(list)
    for row in variants:
        if row['category'] == 'Camera Viewpoints' and row['name'] not in names and Path(row['bddl']).is_file() and Path(row['official_initial_states']).is_file():
            pools[int(row['base_task_index'])].append(row)
    assert set(pools) == set(range(10)) and min(map(len, pools.values())) >= 4
    tasks = {int(task): choose(pool, 4) for task, pool in pools.items()}
    state_paths = {task: Path(rows[0]['official_initial_states']) for task, rows in tasks.items()}
    states = {task: state_rows(state_paths[task], False) for task in tasks}
    common_length = min(len(state) for state in states.values())
    initial_rows = [index for index in range(common_length) if index not in used][:2]
    assert len(initial_rows) == 2
    clean, camera = [], []
    for task in sorted(tasks):
        options = tasks[task]
        base_task = options[0]['base_task_name']
        clean_bddl = Path(options[0]['bddl']).parent / f'{base_task}.bddl'
        instruction = language(clean_bddl)
        state = states[task]
        start_hashes = {index: digest(state[index].tolist()) for index in initial_rows}
        for index in initial_rows:
            clean.append(dict(case_id=f'camera_holdout_clean_t{task:02d}_i{index:02d}', task_index=task, task=base_task,
                              category='Clean', init_state_id=index, seed=7, state_path=str(state_paths[task]),
                              bddl=str(clean_bddl), bddl_sha256=sha(clean_bddl), state_file_sha256=sha(state_paths[task]),
                              state_row_sha256=start_hashes[index], state_width=state.shape[1]))
        for rank, variant in enumerate(options):
            assert Path(variant['official_initial_states']) == state_paths[task] and variant['base_task_name'] == base_task
            assert language(variant['bddl']) == instruction and variant['base_state_shortcut_matches_official'] == 'True'
            index = initial_rows[rank % len(initial_rows)]
            row = case_record(variant, index, state, names)
            assert row['state_row_sha256'] == start_hashes[index]
            assert not row['official_name_in_recorded_sources']
            camera.append(dict(row, case_id=f"camera_holdout_plus_{row['official_id']:04d}_i{index:02d}"))
    assert len(clean) == 20 and len(camera) == len({row['official_id'] for row in camera}) == 40
    write(HERE / 'camera_candidates.json', dict(scope='Camera-viewpoint only, separately reserved clean and official Long cases. '
          'Names and initialization indices were screened against the listed records. Assets and raw start rows are frozen. '
          'Physical and renderer qualification are pending.', candidates='reserved_unscored',
          inventory=sha(inventory), availability=sha(audit_path), source=sha(Path(__file__)),
          prior_used_index_numbers=sorted(used), initial_rows=initial_rows,
          clean=clean, camera=camera, model_training_inputs=0, policy_scores_used_for_selection=0, policy_rollouts=0))
    print('reserved',len(clean),'clean and',len(camera),'camera variants; initial rows',initial_rows,flush=True)


if __name__ == '__main__':
    main()
