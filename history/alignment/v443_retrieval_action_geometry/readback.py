"""Separate changes in planned action magnitude from changes in planned direction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
VERIFIED = HERE.parent / 'v440_clean_patch_memory_retrieval/verified.json'
ARCHIVE = HERE.parent / 'v251_pregrasp_action_causality/GPU_7222482/completed.json'
PLAN = HERE / 'plan.json'
XYZ = slice(0, 3)
ROT = slice(3, 6)
EPS = 1e-6
ARMS = ('native', 'matched', 'common', 'norm_only', 'direction_only', 'fixed_damping')


def read(path):
    return json.loads(path.read_text())


def write_new(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def separate(native, common):
    n = np.linalg.norm(native, axis=1, keepdims=True)
    c = np.linalg.norm(common, axis=1, keepdims=True)
    valid = (n > EPS) & (c > EPS)
    amplitude = np.where(valid, native * (c / np.maximum(n, EPS)), native)
    direction = np.where(valid, common * (n / np.maximum(c, EPS)), native)
    np.testing.assert_allclose(np.linalg.norm(amplitude, axis=1), np.where(valid[:, 0], c[:, 0], n[:, 0]), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(direction, axis=1), n[:, 0], atol=1e-12)
    return amplitude, direction, int(np.count_nonzero(~valid))


def candidates(record):
    n, m, s = (np.asarray(record['blocks'][k], dtype=np.float64) for k in ('native', 'matched_patch', 'shifted_patch'))
    assert n.shape == m.shape == s.shape == (8, 7)
    assert all(np.isfinite(a).all() for a in (n, m, s))
    values = {name: n.copy() for name in ARMS}
    values['matched'][:, :6] = m[:, :6]
    values['common'][:, :6] = .5 * (m[:, :6] + s[:, :6])
    values['fixed_damping'][:, :6] *= .75
    missing = {}
    for name, coord in (('xyz', XYZ), ('rotation', ROT)):
        norm, direction, invalid = separate(n[:, coord], values['common'][:, coord])
        values['norm_only'][:, coord] = norm
        values['direction_only'][:, coord] = direction
        missing[name] = invalid
    assert all(np.array_equal(a[:, 6], n[:, 6]) and np.isfinite(a).all() for a in values.values())
    return values, missing


def fixture():
    n = np.array([[1., 0., 0.], [0., 2., 0.], [0., 0., 0.]])
    c = np.array([[0., 3., 0.], [0., 0., 1.], [1., 0., 0.]])
    length, direction, invalid = separate(n, c)
    np.testing.assert_array_equal(length, [[3, 0, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(direction, [[0, 1, 0], [0, 0, 2], [0, 0, 0]])
    assert invalid == 1


def freeze():
    fixture()
    write_new(PLAN, dict(sources={str(p): checksum(p) for p in (Path(__file__), VERIFIED, ARCHIVE)},
        arms=ARMS, thresholds=dict(undefined_direction=EPS, fixed_gain=.75),
        comparisons='Every independent clean archived window and both time points for every archived Plus background case.',
        targets='Clean demonstrations for clean, archived native clean action at the same state for Plus.',
        match='Copy the L2 magnitude or direction of the common retrieval action separately for each time and XYZ/rotation group. Preserve original gripper in each arm.',
        primary='First four commands in XYZ and rotation. Report full eight for context.',
        new_updates=0, new_rollouts=0, plus_fit_inputs=0))


def score(record, target):
    truth = np.asarray(target, dtype=np.float64)
    assert truth.shape == (8, 7) and np.isfinite(truth).all()
    values, invalid = candidates(record)
    output = {}
    for arm, chunk in values.items():
        out = output[arm] = {}
        for name, coord in (('xyz', XYZ), ('rotation', ROT)):
            error = chunk[:, coord] - truth[:, coord]
            out[name] = dict(first4=float(np.sqrt(np.square(error[:4]).mean())),
                             full8=float(np.sqrt(np.square(error).mean())),
                             mean_command_norm=float(np.linalg.norm(chunk[:4, coord], axis=1).mean()))
        out['pose_outside_unit_limit'] = bool((np.abs(chunk[:, :6]) > 1.).any())
    return dict(actions=output, near_zero_nonseparable=invalid)


def summarize(rows):
    output = {}
    for arm in ARMS:
        result = output[arm] = {}
        for name in ('xyz', 'rotation'):
            for horizon in ('first4', 'full8', 'mean_command_norm'):
                yes, ref = (np.array([r['actions'][a][name][horizon] for r in rows]) for a in (arm, 'native'))
                result[f'{name}_{horizon}'] = dict(mean=float(yes.mean()), better=int((yes < ref - 1e-12).sum()),
                                                  worse=int((yes > ref + 1e-12).sum()))
        result['pose_outside_unit_limit'] = sum(r['actions'][arm]['pose_outside_unit_limit'] for r in rows)
    return output


def run():
    plan = read(PLAN)
    assert all(checksum(Path(p)) == v for p, v in plan['sources'].items())
    q = read(VERIFIED)
    prior = read(ARCHIVE)['rows']
    assert q['new_rollouts'] == q['updates'] == 0
    cohorts = dict(clean=[], plus_16=[], plus_32=[])
    for r in q['clean']:
        cohorts['clean'].append(dict(episode=r['episode'], task=r['task'], **score(r, r['demonstrated'])))
    for case, r in q['plus'].items():
        a = prior[case]
        assert r['seed'] == a['seed'] and r['physics'] == a['exact_physics'] and r['blocks']['native'] == a['blocks']['ood']
        cohorts[f"plus_{r['lead']}"].append(dict(case=case, task=r['task'], **score(r, a['blocks']['clean'])))
    assert [len(s) for s in cohorts.values()] == [20, 40, 40]
    stats = {g: summarize(r) for g, r in cohorts.items()}
    write_new(HERE / 'completed.json', dict(plan_sha256=checksum(PLAN), summary=stats, cohorts=cohorts,
              parameter_updates=0, scored_rollouts=0, plus_fit_inputs=0))
    for g, v in stats.items():
        print(g, {arm: (round(values['xyz_first4']['mean'], 6), round(values['rotation_first4']['mean'], 6),
                        round(values['xyz_mean_command_norm']['mean'], 6)) for arm, values in v.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().command]()
