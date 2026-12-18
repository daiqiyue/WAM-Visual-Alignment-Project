"""Measure how the completed Long comparison depends on perturbation coverage."""

import json
from pathlib import Path

import numpy as np

from .paired_routing_analysis import read_complete


HERE = Path(__file__).resolve().parent
ACTORS = ('native', 'retrieval', 'success')
SCENE_AND_ROBOT = {'Objects Layout', 'Robot Initial States'}


def summarize(clean, ood, draws):
    def by_task(rows):
        counts = np.zeros((10, len(ACTORS)), dtype=int)
        totals = np.zeros(10, dtype=int)
        for row in rows:
            task = row['task']
            counts[task] += [row[actor] for actor in ACTORS]
            totals[task] += 1
        assert np.all(totals == totals[0]) and totals[0] > 0
        return counts, totals

    clean_counts, clean_totals = by_task(clean)
    ood_counts, ood_totals = by_task(ood)
    sampled_ood = ood_counts[draws].sum(axis=1) / ood_totals[draws].sum(axis=1)[:, None]
    sampled_clean = clean_counts[draws].sum(axis=1) / clean_totals[draws].sum(axis=1)[:, None]

    def estimate(point, distribution):
        return dict(points=100 * point, task_bootstrap_95pp=(100 * np.quantile(distribution, [.025, .975])).tolist())

    native, fixed, router = ood_counts.sum(axis=0).tolist()
    clean_router = int(clean_counts[:, 2].sum())
    return dict(
        starts=len(ood),
        counts=dict(native=native, fixed_retrieval=fixed, router=router),
        router_vs_native=estimate((router - native) / len(ood), sampled_ood[:, 2] - sampled_ood[:, 0]),
        router_vs_fixed=estimate((router - fixed) / len(ood), sampled_ood[:, 2] - sampled_ood[:, 1]),
        router_clean_minus_ood=estimate(clean_router / len(clean) - router / len(ood), sampled_clean[:, 2] - sampled_ood[:, 2]),
    )


def main():
    rows, source = read_complete(HERE / 'expanded_results')
    clean = [row for row in rows if row['category'] == 'Clean']
    ood = [row for row in rows if row['category'] != 'Clean']
    categories = sorted({row['category'] for row in ood})
    assert len(clean) == 20 and len(ood) == 120 and len(categories) == 6 and SCENE_AND_ROBOT.issubset(categories)
    groups = {
        'All six categories': ood,
        'Appearance and sensing': [row for row in ood if row['category'] not in SCENE_AND_ROBOT],
        'Object and robot state': [row for row in ood if row['category'] in SCENE_AND_ROBOT],
        **{f'Exclude {category}': [row for row in ood if row['category'] != category] for category in categories},
    }
    draws = np.random.default_rng(78).integers(0, 10, (20000, 10))
    result = {name: summarize(clean, selected, draws) for name, selected in groups.items()}
    assert result['All six categories']['counts'] == dict(native=73, fixed_retrieval=93, router=95)

    with (HERE / 'official_perturbation_sensitivity.json').open('x') as stream:
        json.dump(dict(source=source, training_orders=1, new_rollouts=0, clean_starts=len(clean),
                       clean_router=sum(row['success'] for row in clean), results=result), stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
