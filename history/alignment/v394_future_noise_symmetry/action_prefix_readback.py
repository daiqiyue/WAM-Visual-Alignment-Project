"""Describe command changes at matched starts without treating diverged states as paired."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .compare_development import BASE, NAMES


def read(path):
    return json.loads(Path(path).read_bytes())


def series(path, expected):
    assert sha256(path.read_bytes()).hexdigest() == expected
    a = np.load(path, allow_pickle=False)
    assert a.ndim == 2 and a.shape[0] >= 8 and a.shape[1] == 7
    assert np.isfinite(a).all() and np.isin(a[:, 6], (-1, 1)).all()
    return a


def close_start(actions):
    condition = actions[:, 6] > 0
    consecutive = np.flatnonzero(np.convolve(condition.astype(np.int16), np.ones(4, dtype=int), 'valid') == 4)
    return int(consecutive[0]) if len(consecutive) else None


def rms(array):
    return float(np.sqrt(np.mean(array ** 2)))


def run(input_path, output_path):
    comparison = read(input_path)
    cases = comparison['slices']['Plus']['same_cases']
    anchor_path = BASE.parent / 'v184_query_free_wrist_policy/development/summary.json'
    anchor = {r['case_id']: r for r in read(anchor_path)['rows'] if r['arm'] == 'query_free_wrist_alignment'}
    source = {value['arm']: {row['case']: row for row in value['rows']}
              for f in comparison['sources'] if (value := read(f)).get('arm') in NAMES}
    assert set(source) == set(NAMES)
    actions = []
    summaries = {}
    for arm in NAMES:
        subjects = []
        for case in cases:
            old, new = anchor[case], source[arm][case]
            assert bool(old['success']) == new['native_success']
            left = series(Path(old['metadata']).with_name('actions.npy'), old['executed_action_array_sha256'])
            folder = BASE / 'development' / arm / 'private_rollouts/rollouts/plus' / case
            right = series(folder / 'actions.npy', new['actions_sha256'])
            first_block = right[:8] - left[:8]
            subjects.append(dict(case=case, category=new['category'], reference_success=new['native_success'],
                                 candidate_success=new['success'], first_block_translation_rms=rms(first_block[:, :3]),
                                 first_block_rotation_rms=rms(first_block[:, 3:6]),
                                 first_block_gripper_difference=int(np.count_nonzero(first_block[:, 6])),
                                 reference_first_sustained_close=close_start(left),
                                 candidate_first_sustained_close=close_start(right)))
        groups = {}
        for label, old, new in (('both_success', True, True), ('gained', False, True),
                                ('lost', True, False), ('both_fail', False, False)):
            cohort = [r for r in subjects if (r['reference_success'], r['candidate_success']) == (old, new)]
            groups[label] = dict(cases=len(cohort), same_first_block_gripper=sum(
                r['first_block_gripper_difference'] == 0 for r in cohort),
                translation_rms_median=float(np.median([r['first_block_translation_rms'] for r in cohort])) if cohort else None,
                rotation_rms_median=float(np.median([r['first_block_rotation_rms'] for r in cohort])) if cohort else None)
        summaries[arm] = groups
        actions.extend(dict(arm=arm, **r) for r in subjects)
    report = dict(matched_plus_cases=len(cases), summary=summaries, cases=actions,
                  source=str(input_path), source_sha256=sha256(input_path.read_bytes()).hexdigest(),
                  scope='First action block starts at matched physical conditions. Later state may diverge.')
    with output_path.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(summaries)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    run(args.input, args.output)
