"""Read back the expanded comparison and report only after every pair is complete."""

from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .analyze import compare
from .expanded_panel import ARMS, CAMERAS, EXECUTION, HERE, checked_arms, checked_execution, locked_inputs
from .route_diagnostic import usage


OUT = HERE / 'expanded_results'


def collect():
    manifest, _, cases, witnesses = locked_inputs()
    identity, shards = checked_execution(cases)
    declaration = {row['case']: row for row in manifest['cases']}
    slot_for = {case: slot for slot, ids in enumerate(shards) for case in ids}
    rows, counts, missing = [], Counter(), {}
    for cid, case in cases.items():
        runs = checked_arms(case, identity)
        counts.update(runs.keys())
        if set(runs) != set(ARMS):
            missing[cid] = [arm for arm in ARMS if arm not in runs]
            continue
        for arm in runs.values():
            case_dir = Path(arm['receipt']).parents[1]
            job = panel.read(case_dir.parent / 'allocation.json')
            assert job['execution'] == identity and job['allocation']['JobId'] == arm['job']
            assert job['shard'] == slot_for[cid] and cid in job['cases'] and not job['training_updates']
            local = panel.read(case_dir / 'qualified_start.json')
            witness = witnesses[cid]
            assert local['first'] == local['second'] == arm['first'] and local['witness'] == witness
            assert all(local['first'][key] == witness[key] for key in witness if key not in CAMERAS)
            assert local['differs_from_archived_rgb'] == [key for key in CAMERAS if arm['first'][key] != witness[key]]
        route = runs['router']
        rows.append(dict(case=cid, task=case['task_index'], category=case['category'], init=case['init_state_id'],
                         official_id=case.get('official_id'),
                         no_known_variant_name_overlap=declaration[cid]['no_known_variant_name_overlap'],
                         success=int(route['success']), choice=route['choice'], score=route['score'],
                         native=int(runs['native']['success']), retrieval=int(runs['retrieval']['success']),
                         **{f'{name}_{field}': run[field] for name, run in runs.items()
                            for field in ('steps', 'reason', 'job', 'receipt')}))
    failed_attempts = sum(1 for _ in HERE.glob('expanded_run_*/*/infrastructure_error.json'))
    coverage = dict(execution=panel.sha(EXECUTION), planned_pairs=len(cases), scored_arms=dict(counts),
                    complete_pairs=len(rows), missing=missing, infrastructure_failures=failed_attempts)
    return manifest, coverage, rows


def rate(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def pooled_delta(rows, control):
    values = np.asarray([row['success'] - row[control] for row in rows])
    tasks = np.asarray([row['task'] for row in rows])
    numerators = np.bincount(tasks, weights=values, minlength=10)
    denominators = np.bincount(tasks, minlength=10)
    rng = np.random.default_rng(78)
    draws = rng.integers(0, 10, (20000, 10))
    samples = numerators[draws].sum(axis=1) / denominators[draws].sum(axis=1)
    return dict(wins=int((values > 0).sum()), losses=int((values < 0).sum()),
                delta_points=100 * float(values.mean()), ci95_points=(100 * np.quantile(samples, [.025, .975])).tolist())


def summarize(manifest, coverage, rows):
    assert not coverage['missing'] and coverage['complete_pairs'] == manifest['estimated_new_scored_rollouts'] // 3
    assert coverage['scored_arms'] == dict.fromkeys(ARMS, 140)
    categories = tuple(manifest['per_category_counts'])
    groups = {name: [row for row in rows if row['category'] == name] for name in categories}
    ood = [row for row in rows if row['category'] != 'Clean']
    groups['OOD'] = ood
    counts = {name: dict(n=len(group), routed=sum(row['choice'] == 'retrieval' for row in group),
                   **{key: sum(row[key] for row in group) for key in ('native', 'retrieval', 'success')})
              for name, group in groups.items()}
    comparisons = {name: {control: compare(group, control) for control in ('native', 'retrieval')}
                   for name, group in groups.items()}
    novel = [row for row in ood if row['no_known_variant_name_overlap']]
    assert len(novel) == manifest['known_name_disjoint_ood']
    novel_result = dict(n=len(novel), successes={arm: sum(row[arm] for row in novel) for arm in ('native', 'retrieval', 'success')},
                        comparisons={control: pooled_delta(novel, control) for control in ('native', 'retrieval')})
    gaps = {arm: 100 * (rate(groups['Clean'], arm) - rate(ood, arm)) for arm in ('native', 'retrieval', 'success')}
    clean_task = np.asarray([rate([row for row in groups['Clean'] if row['task'] == k], 'success') for k in range(10)])
    ood_task = np.asarray([rate([row for row in ood if row['task'] == k], 'success') for k in range(10)])
    draws = np.random.default_rng(78).integers(0, 10, (20000, 10))
    gap_interval = (100 * np.quantile((clean_task - ood_task)[draws].mean(axis=1), [.025, .975])).tolist()
    return dict(coverage=coverage, groups=counts, paired=comparisons, clean_minus_ood_points=gaps,
                router_gap_task_cluster_95pp=gap_interval, no_known_variant_name_overlap=novel_result,
                conditional_random_route=usage(rows), training_instances_per_arm=1,
                scope='Official LIBERO-Plus Long subset, six perturbation types and clean. Full benchmark coverage is outside this comparison.')


def main(final):
    manifest, coverage, rows = collect()
    print(dict(coverage, missing=list(coverage['missing'])), flush=True)
    if not final:
        return
    summary = summarize(manifest, coverage, rows)
    OUT.mkdir(exist_ok=False)
    table = OUT / 'paired_cases.csv'
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    panel.write(OUT / 'analysis.json', dict(summary, case_table=panel.sha(table)))
    lines = ['# Six-perturbation LIBERO-Plus Long comparison', '',
             '| Evaluation | Native v184 | Fixed retrieval | Appearance router |', '|---|---:|---:|---:|']
    for label, row in summary['groups'].items():
        trials = row['n']
        scores = ' | '.join(f'{row[arm]}/{trials}' for arm in ('native','retrieval','success'))
        lines.append(f'| {label} | {scores} |')
    for arm in ('native', 'retrieval'):
        effect = summary['paired']['OOD'][arm]
        lo, hi = effect['ci95_points']
        lines.extend(['', f"OOD against {arm} gained {effect['wins']} cases and lost {effect['losses']}. "
                      f"The net change was {effect['delta_points']:+.1f} points with a descriptive task-cluster interval of "
                      f"[{lo:+.1f}, {hi:+.1f}]."])
    low, high = summary['router_gap_task_cluster_95pp']
    lines.extend(['', f"The router's clean-to-OOD gap was {summary['clean_minus_ood_points']['success']:.1f} points "
                  f'with a descriptive task-cluster interval of [{low:+.1f}, {high:+.1f}].', '', summary['scope'], '',
                  '[Paired cases](paired_cases.csv) · [Uncertainty and exposure analyses](analysis.json)'])
    (OUT / 'findings.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true')
    main(parser.parse_args().final)
