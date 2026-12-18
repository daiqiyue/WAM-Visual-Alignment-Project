"""Isolate the effect of adding verified original clean terminal labels."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from . import fit as original


HERE = Path(__file__).resolve().parent
RUNS = HERE / 'expanded_fit'
BASELINE = HERE / 'GPU_7592523/verified.json'
ORIGINAL_ROWS = original.registered_rows
ORIGINAL_PLAN = original.PLAN


def augmented(summary, roles):
    receipt = read(summary)
    assert receipt['plus_training_inputs'] == 0 and receipt['unchanged_validation_events'] == 59
    base = ORIGINAL_ROWS()
    train = {r['episode_index']: r['task_index'] for r in read(original.SPLIT)['episodes'] if r['split'] == 'train'}
    ids = {(r['episode'], r['release'], r['role']) for r in base}
    added = []
    for filename, expected in receipt['assets'].items():
        path = Path(filename)
        assert sha(path) == expected
        contents = read(path)
        task = contents['task']
        for row in contents['rows']:
            role = '/'.join((str(task), *row['goal']))
            key = (row['episode'], row['release'], role)
            assert row['episode'] in train and train[row['episode']] == task
            assert row['split'] == 'train' and key not in ids
            assert row['states'][0]['frame'] == 0
            assert row['states'][1]['frame'] < row['release'] <= row['states'][1]['frame'] + 8
            ids.add(key)
            added.append(dict(row, task=task, role=role))
    assert len(added) == receipt['new_training_events']
    keep = [r for r in added if r['role'] in roles and r['states'][1]['frame'] >= 8]
    dropped = Counter(r['role'] for r in added if r not in keep)
    sorted_rows = sorted(base+keep, key=lambda r: (r['task'], r['episode'], r['release'], r['role']))
    return sorted_rows, keep, dropped


def freeze(extension_job):
    RUNS.mkdir(exist_ok=True)
    summary = HERE / f'extension_CPU_{extension_job}/verified.json'
    contract = read(ORIGINAL_PLAN)
    assert all(sha(Path(p)) == h for p, h in contract['sources'].items())
    assert read(BASELINE)['plan'] == sha(ORIGINAL_PLAN)
    rows, keep, dropped = augmented(summary, contract['roles'])
    if not keep:
        raise ValueError('No additional validated clean events in the common placement roles')
    eligible = Counter(r['split'] for r in rows if r['role'] in contract['roles'] and r['states'][1]['frame'] >= 8)
    assert eligible['validation'] == contract['eligible_events']['validation'] == 57
    assert eligible['train'] == contract['eligible_events']['train'] + len(keep)
    more = [Path(__file__), HERE / 'EXPANDED_FIT.sbatch', summary, ORIGINAL_PLAN, BASELINE]
    sources = dict(contract['sources'], **{str(p): sha(p) for p in more})
    paths = read(summary)['assets']
    sources.update(paths)
    lock = RUNS / 'execution.json'
    write(lock, dict(contract, sources=sources, eligible_events=eligible, parent=sha(ORIGINAL_PLAN),
                     added_training_events=len(keep), not_in_common_roles_or_temporal_support=dropped,
                     expanded_registry=str(summary)))
    print('Expanded common roles', dict(eligible), 'added', len(keep), flush=True)


def run():
    plan = RUNS / 'execution.json'
    recipe = read(plan)
    summary = Path(recipe['expanded_registry'])
    def rows():
        return augmented(summary, recipe['roles'])[0]

    # Keep the historical fit and its source hashes immutable.
    with patch.multiple(original, HERE=RUNS, PLAN=plan, registered_rows=rows):
        original.run()
    import os
    out = RUNS / f"GPU_{os.environ['SLURM_JOB_ID']}"
    current = read(out / 'verified.json')
    previous = read(BASELINE)
    old, new = previous['validation'], current['validation']
    fields = ('episode', 'frame', 'role', 'task', 'target_xy', 'bilateral')
    assert len(old) == len(new) == 57
    assert all(all(a[k] == b[k] for k in fields) for a,b in zip(old,new,strict=True))
    measures = {}
    for arm in original.ARMS:
        diff = np.asarray([b['error_cm'][arm]-a['error_cm'][arm] for a,b in zip(old,new,strict=True)])
        measures[arm] = dict(old=previous['scores']['all'][arm], expanded=current['scores']['all'][arm],
                             improved_events=int(sum(diff < 0)), mean_error_change_cm=float(diff.mean()))
    write(out / 'same_validation_comparison.json', dict(original=sha(BASELINE), expanded=sha(out / 'verified.json'),
          common_validation_events=57, additional_training_events=recipe['added_training_events'],
          excluded_new_roles=recipe['not_in_common_roles_or_temporal_support'], measures=measures,
          plus_training_inputs=0, scored_rollouts=0))
    print(measures, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('extension_job', type=int)
    args = parser.parse_args()
    freeze(args.extension_job)
    run()
