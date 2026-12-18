"""Evaluate persistence of the official comparison across clean training orders."""

from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean, quantiles
import json

from .paired_routing_analysis import analyze, file_digest, read_complete


HERE = Path(__file__).resolve().parent
CONTROLS = ('native', 'retrieval')


def report(orders):
    """Use the same sampled task clusters across orders because the cases are shared."""
    assert set(orders) == {0, 1, 2}
    paired = {}
    task_scores = defaultdict(list)
    for order, rows in orders.items():
        diagnostics = analyze(rows)
        clean, ood = diagnostics['coverage']['Clean'], diagnostics['coverage']['OOD']
        per_task = defaultdict(list)
        for row in rows:
            per_task[row['task']].append(row)
        assert set(per_task) == set(range(10))
        counts = {}
        for group in ('Clean', 'OOD'):
            cases = [row for row in rows if (row['category'] == 'Clean') == (group == 'Clean')]
            counts[group] = dict(cases=len(cases), **{arm: sum(row[arm] for row in cases) for arm in (*CONTROLS, 'success')})
        effects = dict(ood_gap_points=100 * (clean['success'] * ood['n'] - ood['success'] * clean['n']) / (clean['n'] * ood['n']),
                       clean_difference_points=100 * (counts['Clean']['success'] - counts['Clean']['native']) / clean['n'],
                       **{f'ood_gain_vs_{arm}_points': 100 * (counts['OOD']['success'] - counts['OOD'][arm]) / ood['n']
                          for arm in CONTROLS})
        effects['meets_point_gates'] = (effects['ood_gap_points'] <= 10 and effects['clean_difference_points'] >= -5
                                        and effects['ood_gain_vs_native_points'] >= 10)
        paired[order] = dict(counts=counts, effects=effects, diagnostics=diagnostics)
        for task, rows in per_task.items():
            clean = [row for row in rows if row['category'] == 'Clean']
            ood = [row for row in rows if row['category'] != 'Clean']
            assert (len(clean), len(ood)) == (2, 12)
            task_scores[task].append((mean(row['success'] - row['native'] for row in ood),
                                      mean(row['success'] - row['retrieval'] for row in ood),
                                      mean(row['success'] for row in clean) - mean(row['success'] for row in ood)))

    metrics = ('ood_gain_vs_native_points', 'ood_gain_vs_retrieval_points', 'ood_gap_points')
    task_means = [tuple(100 * mean(values) for values in zip(*task_scores[task])) for task in range(10)]
    generator = Random(78)
    draws = [tuple(mean(values) for values in zip(*generator.choices(task_means, k=10))) for _ in range(20000)]
    pooled = {}
    for index, metric in enumerate(metrics):
        estimates = [row['effects'][metric] for row in paired.values()]
        interval = quantiles([draw[index] for draw in draws], n=40, method='inclusive')
        pooled[metric] = dict(mean=mean(estimates), order_range=[min(estimates), max(estimates)],
                              paired_task_cluster_95=[interval[0], interval[-1]])
    return dict(orders=paired, shared_task_summary=pooled,
                scope='Three training orders from the same 5,000-update initial model, under the same official case list. '
                      'Task intervals condition on those three models and pair the same tasks across orders. '
                      'Variation across orders is shown as a range.')


def main():
    declaration = HERE / 'replica_evaluation_lock.json'
    case_lock = json.loads(declaration.read_text())
    assert case_lock['variants'] == [1, 2] and len(case_lock['fixed_case_ids']) == 140
    assert all(file_digest(Path(path)) == digest for path, digest in case_lock['sources'].items())
    primary = HERE / 'expanded_execution.json'
    experiment = json.loads((HERE / 'expanded_comparison_lock.json').read_text())
    roots = {0: HERE, **{seed: HERE / 'replica_evaluation' / f'order_{seed}' for seed in case_lock['variants']}}
    orders, sources = {}, {}
    checkpoints = {experiment['policy_checkpoint_identity']}
    canonical = {}
    for order, root in roots.items():
        directory = root / 'expanded_results'
        rows, sources[order] = read_complete(directory)
        analysis = json.loads((directory / 'analysis.json').read_text())
        execution = root / 'execution.json' if order else primary
        identity = file_digest(execution)
        assert analysis['coverage']['execution'] == identity and not analysis['coverage']['missing']
        assert analysis['coverage']['scored_arms'] == dict.fromkeys(('native', 'retrieval', 'router'), 140)
        assert [row['case'] for row in rows] == case_lock['fixed_case_ids']
        for row in rows:
            attributes = tuple(row[key] for key in ('task', 'category', 'init', 'official_id', 'no_known_variant_name_overlap'))
            assert canonical.setdefault(row['case'], attributes) == attributes
        if order:
            binding = json.loads(execution.read_text())
            assert binding['seed'] == order and binding['science'] == file_digest(declaration)
            assert binding['primary'] == file_digest(primary)
            checkpoints.add(binding['checkpoint'])
        orders[order] = rows
        sources[order]['execution'] = identity
    assert len(checkpoints) == 3
    with (HERE / 'replicated_official_panel.json').open('x') as stream:
        stream.write(json.dumps(dict(sources=sources, **report(orders)), indent=2) + '\n')


if __name__ == '__main__':
    main()
