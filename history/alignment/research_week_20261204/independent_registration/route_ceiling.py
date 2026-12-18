"""How much of a completed panel could switching among the recorded policies solve?"""

from argparse import ArgumentParser
import json

from .report import groups, recorded, tabulate
from .reserve import ARMS, HERE


def summarize(rows):
    grouped = groups(rows)
    policies = {
        'native_or_retrieval': ('native', 'retrieval'),
        'any_recorded_controller': ARMS,
    }
    scores = {}
    for category, cases in grouped.items():
        category_scores = {}
        for name, arms in policies.items():
            uncovered = [row['case'] for row in cases if not any(row[arm] for arm in arms)]
            rescued = [row['case'] for row in cases if not row['router'] and any(row[arm] for arm in arms)]
            category_scores[name] = dict(attainable=len(cases)-len(uncovered), total=len(cases),
                                         original_router_failed_but_alternative_succeeded=rescued,
                                         no_recorded_controller_succeeded=uncovered)
        scores[category] = category_scores
    clean, shifted = grouped['Clean'], grouped['OOD']
    assert len(clean) == 20 and len(shifted) == 120
    native_clean = sum(row['native'] for row in clean)
    native_ood = sum(row['native'] for row in shifted)
    min_clean = max(0, native_clean - 1)
    min_ood = max(0, native_ood + 12, 6*min_clean - 12)
    upper_bound = scores['OOD']['any_recorded_controller']['attainable']
    return dict(categories=scores, native_clean=native_clean, native_ood=native_ood,
                min_clean_at_allowed_drop=min_clean,
                required_ood_even_if_clean_is_at_allowed_floor=min_ood,
                minimum_additional_ood_successes=max(0, min_ood-upper_bound),
                best_case_gap_points=100*(6*min_clean-upper_bound)/120,
                measured=tabulate(rows))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('order', type=int, choices=range(3))
    args = parser.parse_args()
    identity, rows = recorded([args.order])
    result = summarize(rows)
    path = HERE / f'route_ceiling_order{args.order}.json'
    with path.open('x') as stream:
        json.dump(dict(execution=identity, order=args.order, score_count=len(rows)*len(ARMS), **result,
                       scope='Retrospective bound for selecting one of the four recorded strategies at the start. '
                             'No bound on new controllers or on switching midway through an episode.'),
                  stream, indent=2)
        stream.write('\n')
    print(path)
    print(result['measured']['scores']['Clean']['successes'], result['measured']['scores']['OOD']['successes'])
    print('Best possible covered by existing actors and required OOD',
          result['categories']['OOD']['any_recorded_controller']['attainable'],
          result['required_ood_even_if_clean_is_at_allowed_floor'])
