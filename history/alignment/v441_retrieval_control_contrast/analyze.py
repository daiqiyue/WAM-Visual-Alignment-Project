"""Test whether cancelling the common retrieval effect preserves clean actions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RETRIEVAL = ROOT.parent / 'v440_clean_patch_memory_retrieval/verified.json'
ARCHIVE = ROOT.parent / 'v251_pregrasp_action_causality/GPU_7222482/completed.json'
PLAN = ROOT / 'plan.json'
MODES = ('native', 'matched_pose', 'common_pose', 'difference_pose', 'difference_rotation',
         'native_close_difference', 'unfamiliar_difference')
POSE = slice(0, 6)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_new(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def pending_close(chunk):
    closed = chunk[:, 6] < 0.5
    return bool(not closed[0] and any(closed[i:i + 3].all() for i in range(1, 5)))


def interventions(blocks, unfamiliar):
    native, matched, shifted = (np.asarray(blocks[k], dtype=np.float64)
                                for k in ('native', 'matched_patch', 'shifted_patch'))
    assert native.shape == matched.shape == shifted.shape == (8, 7)
    assert all(np.isfinite(x).all() for x in (native, matched, shifted))
    common = 0.5 * (matched + shifted) - native
    difference = 0.5 * (matched - shifted)
    rotation = difference.copy()
    rotation[:, :3] = 0
    deltas = (np.zeros_like(native), matched - native, common, difference, rotation,
              difference if pending_close(native) else np.zeros_like(native),
              difference if unfamiliar else np.zeros_like(native))
    result = {}
    for mode, change in zip(MODES, deltas, strict=True):
        chunk = native.copy()
        chunk[:, POSE] += change[:, POSE]
        assert np.array_equal(chunk[:, 6], native[:, 6])
        result[mode] = chunk
    np.testing.assert_allclose(result['matched_pose'][:, POSE] - native[:, POSE],
                               (common + difference)[:, POSE], atol=1e-12, rtol=1e-12)
    return result, common, difference


def fixture():
    a = np.ones((8, 7))
    a[4:7, 6] = -1.
    a[7, 6] = 1.
    blocks = dict(native=a, matched_patch=a + 1.5, shifted_patch=a + 0.5)
    candidates, common, difference = interventions(blocks, False)
    assert (common == 1).all() and (difference == .5).all()
    assert np.array_equal(candidates['native_close_difference'], candidates['difference_pose'])
    assert np.array_equal(candidates['unfamiliar_difference'], a)
    assert np.array_equal(candidates['difference_rotation'][:, :3], a[:, :3])
    assert not pending_close(np.ones_like(a))
    assert not pending_close(-np.ones_like(a))


def freeze():
    fixture()
    scores = read(RETRIEVAL)
    assert scores['bank_train_episodes'] == 60 and scores['updates'] == scores['new_rollouts'] == 0
    keys = {}
    for task in range(10):
        episodes = sorted(r['episode'] for r in scores['clean'] if r['task'] == task)
        assert len(episodes) == 2 and episodes[0] != episodes[1]
        order = sorted(episodes, key=lambda i: hashlib.sha256(f'v441/{i}'.encode()).hexdigest())
        keys[str(task)] = dict(calibration=order[0], independent=order[1])
    write_new(PLAN, dict(sources={str(p): hash_file(p) for p in (Path(__file__), RETRIEVAL, ARCHIVE)},
        measures=MODES, clean_episode_partition=keys,
        eligibility='Use clean calibration 10 episodes to set lower 10th percentile of median DINOv3 similarity, method=lower, strict less. Other 10 episodes are independent of the cutoff.',
        confirmatory_clean_for_fixed_arms=20, signal='Identify a 3-command closure within native plan from an initially open command. No robot state or labels from the future.',
        target='Published archived native clean action at same state for the two exposed Plus cohorts, original demonstration action for clean.',
        primary='First-four step translation and rotation RMS. Preserve the native gripper commands in all arms.',
        compare='Per group, report paired mean RMS and win/loss counts. Both background times are repeated observations of the same 40 cases.',
        parameter_updates=0, plus_fit_inputs=0, scored_rollouts=0))


def evaluate(row, truth, unfamiliar):
    y = np.asarray(truth, dtype=np.float64)
    assert y.shape == (8, 7) and np.isfinite(y).all()
    choices, common, difference = interventions(row['blocks'], unfamiliar)
    matrix = np.stack(list(choices.values()))
    delta = matrix - choices['native']
    xyz_error = np.sqrt(np.square(matrix[:, :4, :3] - y[:4, :3]).mean(axis=(1, 2)))
    rot_error = np.sqrt(np.square(matrix[:, :4, 3:6] - y[:4, 3:6]).mean(axis=(1, 2)))
    gripper = int(np.count_nonzero((matrix[0, :, 6] < .5) != (y[:, 6] < .5)))
    movement = np.abs(delta).max(axis=(1, 2))
    bounds = np.abs(matrix[:, :, POSE]).max(axis=(1, 2))
    err = y[:4] - choices['native'][:4]
    budget = {}
    for name, subspace in (('xyz', slice(0, 3)), ('rotation', slice(3, 6))):
        e = err[:, subspace]
        c = common[:4, subspace]
        d = difference[:4, subspace]
        budget[name] = dict(common_dot=float((e * c).sum()), common_energy=float((c**2).sum()),
                            difference_dot=float((e * d).sum()), difference_energy=float((d**2).sum()))
    return dict(task=row['task'], native_pending_close=pending_close(choices['native']),
                low_clean_support=unfamiliar, similarity=row['match_similarities'][0],
                gripper_disagreement=gripper,
                rms={m: dict(xyz=float(x), rotation=float(r), changed=bool(c), abs_native_space_max=float(b))
                     for m, x, r, c, b in zip(MODES, xyz_error, rot_error, movement, bounds, strict=True)},
                squared_error_terms=budget)


def summarize(rows):
    errors = {}
    for m in MODES:
        covariance = {}
        for coord in ('xyz', 'rotation'):
            m1, m0 = (np.array([r['rms'][arm][coord] for r in rows]) for arm in (m, 'native'))
            delta = m1 - m0
            covariance[coord] = dict(mean=float(m1.mean()), better=int((delta < -1e-12).sum()),
                                     worse=int((delta > 1e-12).sum()))
        errors[m] = dict(changed=sum(r['rms'][m]['changed'] for r in rows),
                         outside_unit_pose=sum(r['rms'][m]['abs_native_space_max'] > 1. for r in rows),
                         rms=covariance)
    directions = {}
    for coord in ('xyz', 'rotation'):
        directions[coord] = {key: sum(r['squared_error_terms'][coord][key] for r in rows)
                             for key in rows[0]['squared_error_terms'][coord]}
    return dict(n=len(rows), native_close_count=sum(r['native_pending_close'] for r in rows),
                low_support_count=sum(r['low_clean_support'] for r in rows),
                shared_gripper_disagreements=sum(r['gripper_disagreement'] for r in rows),
                metrics=errors, error_decomposition=directions)


def run():
    plan = read(PLAN)
    assert all(hash_file(Path(p)) == h for p, h in plan['sources'].items())
    source = read(RETRIEVAL)
    original = read(ARCHIVE)['rows']
    calibration_episodes = {r['calibration'] for r in plan['clean_episode_partition'].values()}
    calibration = [r['match_similarities'][0] for r in source['clean'] if r['episode'] in calibration_episodes]
    assert len(calibration) == 10
    threshold = float(np.quantile(calibration, .1, method='lower'))
    groups = dict(clean_all=[], clean_calibration=[], clean_independent=[], plus_16=[], plus_32=[])
    for row in source['clean']:
        out = dict(episode=row['episode'], frame=row['frame'],
                   **evaluate(row, row['demonstrated'], row['match_similarities'][0] < threshold))
        groups['clean_all'].append(out)
        group = 'clean_calibration' if row['episode'] in calibration_episodes else 'clean_independent'
        groups[group].append(out)
    for key, row in source['plus'].items():
        anchor = original[key]
        assert row['seed'] == anchor['seed'] and row['physics'] == anchor['exact_physics']
        assert row['blocks']['native'] == anchor['blocks']['ood']
        out = dict(case=key, **evaluate(row, anchor['blocks']['clean'], row['match_similarities'][0] < threshold))
        groups[f"plus_{row['lead']}"].append(out)
    assert [len(g) for g in groups.values()] == [20, 10, 10, 40, 40]
    summary = {k: summarize(vals) for k, vals in groups.items()}
    write_new(ROOT / 'completed.json', dict(plan_sha256=hash_file(PLAN), cutoff=threshold, summary=summary, rows=groups,
              updates=0, scored_rollouts=0, plus_fit_inputs=0))
    for name, cohort in summary.items():
        values = {m: (round(v['rms']['xyz']['mean'], 5), round(v['rms']['rotation']['mean'], 5), v['changed'])
                  for m, v in cohort['metrics'].items()}
        print(name, cohort['n'], 'native_close', cohort['native_close_count'], 'unfamiliar', cohort['low_support_count'], values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().stage]()
