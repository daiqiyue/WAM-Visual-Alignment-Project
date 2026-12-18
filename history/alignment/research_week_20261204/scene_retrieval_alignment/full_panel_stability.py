"""Measure action sensitivity across appearances at byte-identical physical starts."""

from pathlib import Path

import numpy as np

from .full_panel import CATEGORIES, HERE, LOCK, locate, read, sha, write


def action_pair(spec):
    result = locate(spec)
    assert result is not None
    path, trial = result
    native = Path(spec['reference']['metadata']).parent
    commands = (native/'actions.npy', path.parent/'actions.npy')
    assert sha(commands[0]) == spec['reference']['executed_action_array_sha256']
    assert sha(commands[1]) == trial['actions']
    actions = [np.load(p, allow_pickle=False) for p in commands]
    return dict(actions=actions, physical_hash=trial['initial'], source=trial['source'],
                success=[int(spec['reference']['success']), trial['success']])


def compare(clean, ood):
    result = {'same_donor': clean['source'] == ood['source'], 'arms': {}}
    for i,arm in enumerate(('native', 'retrieval')):
        c, d = clean['actions'][i], ood['actions'][i]
        a, b = c[:8], d[:8]
        assert a.shape == b.shape == (8,7)
        result['arms'][arm] = dict(
            same_first_packet=bool(np.array_equal(a,b)),
            same_complete_tape=bool(np.array_equal(c,d)),
            mean_abs_first_xyz_command=float(np.abs(a[:,:3]-b[:,:3]).mean()),
            clean_success=clean['success'][i], ood_success=ood['success'][i])
    return result


def main():
    spec = read(LOCK)['cases']
    clean = {}
    for row in spec:
        if row['suite'] == 'clean':
            key = row['task_index'], row['spec']['init_state_id']
            clean[key] = action_pair(row)
    assert len(clean) == 20
    rows, excluded = [], []
    for row in spec:
        if row['suite'] != 'plus':
            continue
        key = row['task_index'], row['spec']['init_state_id']
        perturbed = action_pair(row)
        if perturbed['physical_hash'] != clean[key]['physical_hash']:
            excluded.append(row['case_id'])
            continue
        rows.append(dict(case=row['case_id'], task=key[0], init=key[1],
                         category=row['category'], **compare(clean[key],perturbed)))
    assert len(rows) + len(excluded) == 120
    result = {}
    for category in (*CATEGORIES[1:], 'All OOD'):
        group = [r for r in rows if category == 'All OOD' or r['category'] == category]
        result[category] = {'paired_starts': len(group), 'same_donor': sum(r['same_donor'] for r in group)}
        for arm in ('native', 'retrieval'):
            arms = [r['arms'][arm] for r in group]
            result[category][arm] = dict(
                same_first_packet=sum(r['same_first_packet'] for r in arms),
                same_complete_tape=sum(r['same_complete_tape'] for r in arms),
                median_first_xyz_change=float(np.median([r['mean_abs_first_xyz_command'] for r in arms])),
                clean_to_ood_failure=sum(r['clean_success'] and not r['ood_success'] for r in arms))
    write(HERE/'full_panel_results/appearance_stability.json',
          dict(tables=result, rows=rows, unpaired_state=excluded, design_sha256=sha(LOCK),
               metric_units='Physical controller command units before conversion to Cartesian displacement',
               scope='Observational comparison; same initial state, potential state divergence after first command'))
    print(result, flush=True)


if __name__ == '__main__':
    main()
