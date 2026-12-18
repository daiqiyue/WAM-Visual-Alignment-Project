"""Measure case coverage of the already scored policy portfolio without fitting."""

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE.parent

WIDE = {
    'scene_retrieval_alignment/results/cases.csv': ('native', 'base', 'shuffled', 'rank'),
    'grasp_aware_retrieval/direct_results/paired_cases.csv': ('base', 'source_only', 'relation'),
    'pre_release_geometry/results/cases.csv': ('base', 'anchor'),
    'grasp_handoff/results/cases.csv': ('base', 'selective', 'scheduled'),
    'visual_placement/results/cases.csv': ('prior', 'dino_shuffled', 'dino'),
    'initial_visual_grasp/results/cases.csv': ('prior', 'dino_shuffled', 'dino'),
}
LONG = 'motion_direct/result/cases.csv'
CLEAN = 'Clean'


def rows(path):
    with (W/path).open(newline='') as f:
        return list(csv.DictReader(f))


def outcomes(table, definition):
    scores = {}
    for r in table:
        case = r['case']
        assert r['category'] == definition[case] and case not in scores
        scores[case] = r
    assert scores.keys() == definition.keys()
    return scores


def main():
    source = rows(next(iter(WIDE)))
    categories = {r['case']: r['category'] for r in source}
    assert len(source) == len(categories) == 40
    assert all(sum(x == category for x in categories.values()) == 10 for category in set(categories.values()))

    policies = {}
    for path, names in WIDE.items():
        group = path.split('/')[0]
        table = outcomes(rows(path), categories)
        for name in names:
            policies[f'{group}/{name}'] = {c for c, row in table.items() if int(row[name])}
        if group != 'scene_retrieval_alignment' and 'base' in names:
            assert policies[f'{group}/base'] == policies['scene_retrieval_alignment/base']
    table = rows(LONG)
    for arm in sorted({r['arm'] for r in table}):
        results = outcomes((r for r in table if r['arm'] == arm), categories)
        policies[f'motion_direct/{arm}'] = {c for c, row in results.items() if int(row['success'])}
    native = policies['scene_retrieval_alignment/native']
    for path in [*WIDE, LONG]:
        assert all((r['case'] in native) == bool(int(r['native'])) for r in rows(path))

    panel = sorted(set(categories.values())) + ['OOD']

    def counts(wins):
        return {g: sum(categories[c] == g if g != 'OOD' else categories[c] != CLEAN for c in wins) for g in panel}

    pooled = set().union(*policies.values())
    duo = native | policies['scene_retrieval_alignment/base']
    data = dict(cases=40, formal_or_protected_touched=False, evidence_only_no_new_rollouts=True,
                scope='retrospective union of successes on one exposed start per task and condition',
                individual={p: counts(wins) for p, wins in policies.items()},
                native_or_original_scene=counts(duo), all_recorded_policies=counts(pooled),
                none_succeeded=sorted(categories.keys()-pooled),
                sources={p: hashlib.sha256((W/p).read_bytes()).hexdigest() for p in [*WIDE,LONG]})
    (HERE/'portfolio_bound.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(data['native_or_original_scene'],data['all_recorded_policies'],data['none_succeeded'])


if __name__ == '__main__':
    main()
