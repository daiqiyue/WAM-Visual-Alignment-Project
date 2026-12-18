"""Compare appearance-perturbed rollouts with clean rollouts from identical physical starts."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .paired_routing_analysis import file_digest, read_complete


HERE = Path(__file__).resolve().parent
ARMS = {'native': 'native', 'retrieval': 'retrieval', 'router': 'success'}


def checked_actions(row, arm, plan):
    job = row[f'{arm}_job']
    relative = Path(f'fresh_panel_run_{job}') / row['case'] / arm / 'verified.json'
    roots = (HERE, HERE / 'fresh_panel_reset_recovery')
    receipt_path, = (root / relative for root in roots if (root / relative).is_file())
    receipt = json.loads(receipt_path.read_text())
    assert receipt['job'] == job
    assert receipt['plan'] == plan and receipt['case'] == row['case'] and receipt['arm'] == arm
    assert receipt['first']['physics'] == row['start'] and receipt['success'] == row[ARMS[arm]]
    path = receipt_path.with_name('actions.npy')
    assert file_digest(path) == receipt['assets'][path.name]
    actions = np.load(path, allow_pickle=False)
    assert actions.shape == (receipt['steps'], 7) and actions.shape[0] >= 8 and np.isfinite(actions[:8]).all()
    assert np.isin(actions[:8, -1], (-1, 1)).all()
    return receipt, actions[:8, :].astype(np.float64)


def summarize(pairs):
    transitions = Counter((pair['clean_success'], pair['ood_success']) for pair in pairs)
    eligible = transitions[1, 1] + transitions[1, 0]
    return dict(n=len(pairs), both_success=transitions[1, 1], clean_only=transitions[1, 0],
                ood_only=transitions[0, 1], neither_success=transitions[0, 0],
                successes_retained_among_clean_successes=dict(successes=transitions[1, 1], eligible=eligible),
                median_initial_translation_rms=float(np.median([pair['translation_rms'] for pair in pairs])),
                median_initial_rotation_rms=float(np.median([pair['rotation_rms'] for pair in pairs])),
                any_gripper_change=sum(pair['gripper_changed'] for pair in pairs))


def main():
    directory = HERE / 'fresh_panel_results'
    rows, source = read_complete(directory)
    info = json.loads((directory / 'analysis.json').read_text())
    clean = {(row['task'], row['row']): row for row in rows if row['category'] == 'Clean'}
    ood = [row for row in rows if row['category'] != 'Clean']
    condition_counts = Counter((row['task'], row['row'], row['category']) for row in ood)
    assert len(rows) == 210 and len(clean) == 30 and len(ood) == 180
    assert len(condition_counts) == 90 and set(condition_counts.values()) == {2}
    plan = info['coverage']['plan']
    analysis = {}
    for arm, key in ARMS.items():
        clean_readbacks = {start: checked_actions(row, arm, plan) for start, row in clean.items()}
        groups = defaultdict(list)
        solved_variants = Counter()
        for row in ood:
            start = row['task'], row['row']
            reference, base_actions = clean_readbacks[start]
            test, test_actions = checked_actions(row, arm, plan)
            assert reference['first']['raw'] == test['first']['raw']
            assert reference['first']['physics'] == test['first']['physics']
            assert all(reference['first']['observation'][field] == test['first']['observation'][field]
                       for field in ('proprio_sha256', 'instruction'))
            difference = test_actions[:, :6] - base_actions[:, :6]
            pair = dict(case=row['case'], clean_case=clean[start]['case'], clean_success=reference['success'],
                        ood_success=row[key], translation_rms=float(np.sqrt(np.mean(difference[:, :3]**2))),
                        rotation_rms=float(np.sqrt(np.mean(difference[:, 3:]**2))),
                        gripper_changed=bool(np.any(test_actions[:, 6] != base_actions[:, 6])),
                        same_retrieval_donor=(reference['donor'] == test['donor']) if arm == 'retrieval' else None,
                        same_router_choice=(reference['choice'] == test['choice']) if arm == 'router' else None)
            groups[row['category']].append(pair)
            groups['OOD'].append(pair)
            solved_variants[start] += row[key]
        clean_success_cases = [start for start, row in clean.items() if row[key]]
        analysis[arm] = dict(groups={label: summarize(items) for label, items in groups.items()},
                             starts_successful_on_clean_and_all_six=sum(solved_variants[start] == 6 for start in clean_success_cases),
                             clean_success_starts=len(clean_success_cases),
                             successful_variant_count_histogram=dict(sorted(Counter(solved_variants.values()).items())),
                             per_case=groups['OOD'])
    output = HERE / 'independent_210_same_physics_readback.json'
    with output.open('x') as handle:
        handle.write(json.dumps(dict(source=source, analysis=analysis, start_pairs=180,
                                     scope='Completed familiar-variant panel. The first replanning chunk was generated '
                                           'from the verified starting observations. Later states can diverge. '
                                           'This audit fits no parameters and adds no rollouts.'), indent=2) + '\n')


if __name__ == '__main__':
    main()
