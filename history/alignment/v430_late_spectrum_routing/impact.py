"""Verify when actions first diverge and summarize paired rollout gains."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from . import evaluate as exp


def action_array(row):
    path = Path(row['metadata']).with_name('actions.npy')
    assert exp.sha(path) == row['executed_action_array_sha256']
    values = np.load(path, allow_pickle=False)
    assert values.shape == (row['steps'], 7) and np.isfinite(values).all()
    return values


def run():
    source = exp.BASE / 'verified_140.json'
    paired = exp.read(source)
    plan = exp.read(exp.PLAN)
    assert paired['plan'] == plan['identity_sha256']
    baseline = {r['case_id']: r for r in exp.proof_rows()}
    scored = {r['case_id']: r for i in range(7) for r in exp.read(exp.BRANCH / f'verified_shard{i}.json')['rows']}
    rows, groups = [], defaultdict(list)
    assert len(baseline) == len(scored) == len(paired['rows']) == 140
    for row in paired['rows']:
        case = row['case']
        native, candidate = baseline[case], scored[case]
        assert row['baseline'] == bool(native['success']) and row['success'] == bool(candidate['success'])
        left, right = action_array(native), action_array(candidate)
        count = min(len(left), len(right))
        actual = np.flatnonzero(np.any(left[:count] != right[:count], axis=-1))
        first = int(actual[0]) if len(actual) else None
        assert first is not None or len(left) == len(right)
        if first is not None:
            assert row['first_image_edit'] is not None and first >= row['first_image_edit'] >= exp.SWITCH_STEP
            changed = (left[first] != right[first]).tolist()
        else:
            assert row['success'] == row['baseline']
            changed = None
        result = dict(row, first_action_change=first, first_change_columns=changed, perturbation=native['perturbation'])
        rows.append(result)
        groups[row['category']].append(result)
        if row['category'] != 'Clean':
            groups['Plus'].append(result)
    summaries = {}
    rng = np.random.default_rng(430)
    for name, records in groups.items():
        edited = [r['first_action_change'] for r in records if r['first_action_change'] is not None]
        task = sorted({r['task'] for r in records})
        deltas = np.array([np.mean([int(r['success'])-int(r['baseline']) for r in records if r['task']==key]) for key in task])
        bootstrap = 100 * deltas[rng.integers(len(task), size=(20_000, len(task)))].mean(axis=1)
        summaries[name] = dict(cases=len(records), changed_actions=len(edited), median_first_different_command=median(edited) if edited else None,
                               net_cases=sum(r['success'] for r in records)-sum(r['baseline'] for r in records),
                               task_equal_descriptive_95pp=np.quantile(bootstrap,[.025,.975]).tolist())
    target = exp.BASE / 'action_impact.json'
    assert not target.exists()
    exp.write(target, dict(source_sha256=exp.sha(source), matched_action_file_hashes=280, summary=summaries, rows=rows))
    print('LATE_SPECTRUM_ACTION_IMPACT', summaries, flush=True)


if __name__ == '__main__':
    run()
