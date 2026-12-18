"""Read every matched order-zero trajectory from the four frozen Long panels."""

from collections import Counter
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from .reproduce import (CATEGORIES, FIRST_LOCK, FIRST_REPORT, HERE, PARENT_LOCK, SECOND_CSV,
                        SECOND_LOCK, SECOND_REPORT, WEEK, normalize, task_means)


def later_rows(label, report_path, lock_path, checkpoint, sources):
    report, lock = read(report_path), read(lock_path)
    assert report['lock'] == sha(lock_path) and lock['checkpoint']['digest'] == checkpoint
    assert (lock['seed'], lock['warmup'], lock['step_limit']) == (7, 10, 520)
    assert report['plus_training_inputs'] == lock['plus_training_inputs'] == 0
    paths = [report_path, lock_path]
    if label == 'C':
        csv_path = report_path.with_name('paired.csv')
        assert report['csv_sha256'] == sha(csv_path)
        paths.append(csv_path)
        with csv_path.open(newline='') as handle:
            rows = [dict(r, receipts={a: r[f'{a}_receipt'] for a in ('native', 'router')})
                    for r in csv.DictReader(handle)]
    else:
        rows = report['rows']
    sources.update({str(p): sha(p) for p in paths})
    normalized = []
    for row in rows:
        cid = row['case']
        record = lock['records'][cid]
        case = record['case'] if label == 'C' else record
        assert (int(row['task']), row['category']) == (case['task_index'], case['category'])
        pair = {}
        for arm in ('native', 'router'):
            path = Path(row['receipts'][arm])
            data = read(path)
            assert data['case'] == cid and data['condition'] == arm and data['checkpoint'] == checkpoint
            assert int(data['success']) == int(row[arm]) and data['execution'] == report['lock']
            assert data['reason'] in ('simulator_success', '520_step_limit')
            sources[str(path)] = sha(path)
            pair[arm] = data
        native, router = pair['native'], pair['router']
        assert native['first'] == router['first']
        assert router['choice'] in ('retrieval', 'native')
        if router['choice'] == 'native':
            assert native['assets']['actions.npy'] == router['assets']['actions.npy']
            assert native['success'] == router['success']
        normalized.append(dict(case=cid, task=case['task_index'], category=case['category'],
                               native=int(row['native']), router=int(row['router']), actor=router['choice'],
                               physics=router['first']['post_warmup_simulator_state_sha256'],
                               raw_physics=case['raw_float64_sha256']))
    expected = (*CATEGORIES, 'Language Instructions', 'Clean')
    assert Counter((r['task'], r['category']) for r in normalized) == {
        (task, cond): 4 if label == 'C' else 2 for task in range(10) for cond in expected}
    return normalized


def metrics(rows, draws):
    clean = [r for r in rows if r['category'] == 'Clean']
    scopes = dict(Clean=clean, VisualPhysical=[r for r in rows if r['category'] in CATEGORIES],
                  AllOOD=[r for r in rows if r['category'] != 'Clean'])
    scopes.update({g: [r for r in rows if r['category'] == g] for g in CATEGORIES})
    clean_rates = task_means(clean, lambda r: r['router'])
    results = {}
    for group, examples in scopes.items():
        native = task_means(examples, lambda r: r['native'])
        router = task_means(examples, lambda r: r['router'])
        delta, gap = 100*(router-native), 100*(clean_rates-router)
        results[group] = dict(n=len(examples), native=sum(r['native'] for r in examples),
                              router=sum(r['router'] for r in examples), delta_pp=float(delta.mean()),
                              gap_pp=float(gap.mean()), wins=sum(r['router']>r['native'] for r in examples),
                              losses=sum(r['router']<r['native'] for r in examples),
                              delta_task_interval=np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist(),
                              gap_task_interval=np.quantile(gap[draws].mean(axis=1), [.025,.975]).tolist())
    return results


def main():
    old, old_receipts, checkpoints = normalize()
    panels = {label: [r for r in rows if r['order'] == 0] for label, rows in old.items()}
    previous = {'A': read(FIRST_LOCK)['records'], 'B': read(SECOND_LOCK)['cases']}
    for label, rows in panels.items():
        for row in rows:
            row['raw_physics'] = previous[label][row['case']]['case']['raw_float64_sha256']
    sources = {str(p): sha(p) for p in (FIRST_LOCK, FIRST_REPORT, PARENT_LOCK, SECOND_REPORT, SECOND_LOCK, SECOND_CSV)}
    sources.update(old_receipts)
    results_dir = WEEK / 'heldout_reporting'
    grasp = WEEK / 'grasp_frame'
    panels['C'] = later_rows('C', results_dir/'broad_closed_loop_results/verified.json',
                             results_dir/'broad_closed_loop_lock.json', checkpoints[0], sources)
    panels['D'] = later_rows('D', grasp/'independent_verified.json', grasp/'independent_lock.json',
                             checkpoints[0], sources)
    overlaps = {}
    for left, right in combinations(panels, 2):
        overlaps[f'{left}_{right}'] = {k: len({r[k] for r in panels[left]} & {r[k] for r in panels[right]})
                                       for k in ('case', 'raw_physics', 'physics')}
    assert all(not any(v.values()) for v in overlaps.values())
    draws = np.random.default_rng(61204).integers(10, size=(20_000, 10))
    combined = [dict(r, panel=label) for label, rows in panels.items() for r in rows]
    assert len(combined) == 780
    write(HERE/'four_panel_readback.json', dict(checkpoint=checkpoints[0], sources=sources,
          case_and_physics_overlaps=overlaps, separate={k:metrics(v,draws) for k,v in panels.items()},
          pooled=metrics(combined,draws), rows=combined, new_policy_rollouts=0, plus_training_inputs=0))


if __name__ == '__main__':
    main()
