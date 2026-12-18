"""Quantify the action effect of the locked operator across all paired starts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import screen


def errors(c, reference):
    delta = c[:4, :6] - reference[:4, :6]
    return np.sqrt(np.mean(delta.reshape(4, 2, 3) ** 2, axis=(0, 2))).tolist()


def audit(job):
    src = screen.BASE / f'GPU_{job}/completed.json'
    result, plan = screen.read(src), screen.read(screen.PLAN)
    assert result['plan'] == screen.sha(screen.PLAN) and result['screen_sha256'] == screen.sha(screen.SCREEN)
    assert result['optimizer_updates'] == 0
    pixel = screen.read(screen.SCREEN)
    measured = {r['case']: r for r in result['rows']}
    assert len(measured) == len(result['rows']) == sum(r['changed'] for r in pixel['rows'])
    rows, by_category = [], defaultdict(list)
    cohort = screen.cohort()
    clean = {(r['task_index'], r['init_state_id']): r for r in cohort if r['suite'] == 'clean'}
    for row, from_pixels in zip(cohort, pixel['rows'], strict=True):
        case, category = row['case_id'], row['category']
        assert case == from_pixels['case'] and category == from_pixels['category']
        known = clean[row['task_index'], row['init_state_id']]
        path, ref = (Path(r['metadata']).with_name('actions.npy') for r in (row, known))
        assert screen.sha(path) == row['executed_action_array_sha256']
        assert screen.sha(ref) == known['executed_action_array_sha256']
        baseline, target = (np.load(f, allow_pickle=False)[:8] for f in (path, ref))
        if from_pixels['changed']:
            m = measured[case]
            assert (m['task'], m['category']) == (row['task_index'], category)
            np.testing.assert_array_equal(baseline, np.asarray(m['native']))
            np.testing.assert_array_equal(target, np.asarray(m['reference']))
            edited = np.asarray(m['edited'])
        else:
            edited = baseline
        assert edited.shape == (8, 7) and np.isfinite(edited).all()
        r = dict(case=case, category=category, task=row['task_index'], changed=from_pixels['changed'],
                 action_changed=not np.array_equal(edited, baseline), baseline_xyz_rotation_rms=errors(baseline, target),
                 adjusted_xyz_rotation_rms=errors(edited, target),
                 gripper_commands_changed=int(np.count_nonzero(edited[:, 6] != baseline[:, 6])))
        by_category[category].append(r)
        rows.append(r)
    compare = {}
    for key, group in by_category.items():
        original = np.asarray([r['baseline_xyz_rotation_rms'] for r in group])
        candidate = np.asarray([r['adjusted_xyz_rotation_rms'] for r in group])
        changed = [r for r in group if r['action_changed']]
        compare[key] = dict(cases=len(group), action_changed=len(changed), original_mean=original.mean(axis=0).tolist(),
                            adjusted_mean=candidate.mean(axis=0).tolist(),
                            improved=(candidate < original).sum(axis=0).tolist(),
                            degraded=(candidate > original).sum(axis=0).tolist())
    screen.write(screen.BASE / 'verified_actions.json',
                 dict(plan=screen.sha(screen.PLAN), source_sha256=screen.sha(src), comparison=compare,
                      scored_rollouts=0, rows=rows))
    print('PERIODIC_START_ACTIONS_VERIFIED', compare, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('job')
    audit(cli.parse_args().job)
