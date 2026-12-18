"""Read back coupled pose and gripper interventions from frozen retrieval outputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PLAN = HERE / 'plan.json'
RETRIEVAL = BASE / 'v440_clean_patch_memory_retrieval/verified.json'
TARGET = BASE / 'v251_pregrasp_action_causality/GPU_7222482/completed.json'
CEILING = BASE / 'v445_archived_policy_coverage/completed.json'
ARMS = ('native', 'xyz_only', 'gripper_only', 'xyz_and_gripper', 'consensus_gripper', 'coupled_gate', 'shifted_xyz_gate')


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def write(p, d):
    with p.open('x') as stream:
        json.dump(d, stream, indent=2, allow_nan=False)
        stream.write('\n')


def close_onset(closed):
    return next((i for i in range(4) if closed[i:i + 3].all()), None)


def interventions(blocks):
    n, m, s = (np.asarray(blocks[arm], dtype=np.float64) for arm in ('native', 'matched_patch', 'shifted_patch'))
    assert all(x.shape == (8, 7) and np.isfinite(x).all() and np.isin(x[:, 6], (0., 1.)).all() for x in (n, m, s))
    raw, nearest, shifted = (v[:, 6] for v in (n, m, s))
    consensus = np.where(nearest == shifted, nearest, raw)
    times = [close_onset(x < .5) for x in (raw, nearest, shifted)]
    soon = [t is not None for t in times]
    active = bool(raw[0] >= .5 and soon[1] == soon[2] and soon[0] != soon[1] and not np.array_equal(consensus, raw))
    out = {arm: n.copy() for arm in ARMS}
    for arm in ('xyz_only', 'xyz_and_gripper'):
        out[arm][:, :3] = m[:, :3]
    for arm in ('gripper_only', 'xyz_and_gripper'):
        out[arm][:, 6] = nearest
    out['consensus_gripper'][:, 6] = consensus
    if active:
        for arm, candidate in (('coupled_gate', m), ('shifted_xyz_gate', s)):
            out[arm][:, :3] = candidate[:, :3]
            out[arm][:, 6] = consensus
    assert all(np.array_equal(v[:, 3:6], n[:, 3:6]) for v in out.values())
    return out, dict(activated=active, native_onset=times[0], matched_onset=times[1], shifted_onset=times[2])


def fixture():
    native = np.ones((8, 7))
    alternative = native.copy()
    alternative[:, :3] += 1
    alternative[2:5, 6] = 0
    x, note = interventions(dict(native=native, matched_patch=alternative, shifted_patch=alternative))
    assert note['activated'] and note['matched_onset'] == note['shifted_onset'] == 2
    np.testing.assert_array_equal(x['coupled_gate'], alternative)
    x, note = interventions(dict(native=native, matched_patch=alternative, shifted_patch=native))
    assert not note['activated']
    np.testing.assert_array_equal(x['coupled_gate'], native)
    np.testing.assert_array_equal(x['consensus_gripper'], native)


def freeze():
    fixture()
    write(PLAN, dict(sources={str(p): sha(p) for p in (Path(__file__), RETRIEVAL, TARGET, CEILING)},
        arms=ARMS, rule='Close means binary 0 before simulator conversion. A soon event starts three continuous closing commands in the first four proposed positions.',
        coupling='If native starts open and both retrievals disagree with native on whether to close soon, allow same-step shared gripper decisions and replace XYZ. Alternate control uses shifted XYZ at the same trigger.',
        comparison='Compare xyz and gripper separately to native. Count strict improvements of both and Pareto improvements. Keep native rotation everywhere.',
        protection='Interventions read only policy proposals from the same observable state. Exact clean-twin plans are targets used only for scoring.',
        new_updates=0, plus_fit_inputs=0, new_scored_rollouts=0))


def evaluate(blocks, reference):
    target = np.asarray(reference, dtype=np.float64)
    assert target.shape == (8, 7) and np.isin(target[:, 6], [0., 1.]).all()
    correct = target[:, 6] < .5
    modes, details = interventions(blocks)
    results = {}
    for key, plan in modes.items():
        closed = plan[:, 6] < .5
        results[key] = dict(xyz=float(np.sqrt(np.mean((plan[:4, :3] - target[:4, :3])**2))),
                            grip=int(np.count_nonzero(closed != correct)), early=int((closed & ~correct).sum()),
                            missed=int((~closed & correct).sum()))
    return dict(metrics=results, **details)


def summarize(rows):
    out = {}
    n = [r['metrics']['native'] for r in rows]
    for arm in ARMS:
        m = [r['metrics'][arm] for r in rows]
        dx = np.asarray([x['xyz'] - y['xyz'] for x, y in zip(m, n, strict=True)])
        dg = np.asarray([x['grip'] - y['grip'] for x, y in zip(m, n, strict=True)])
        out[arm] = dict(xyz=float(np.mean([r['xyz'] for r in m])), grip=sum(r['grip'] for r in m),
                        early=sum(r['early'] for r in m), missed=sum(r['missed'] for r in m),
                        both_better=int(((dx < -1e-12) & (dg < 0)).sum()),
                        pareto_better=int((((dx < -1e-12) | (dg < 0)) & (dx <= 1e-12) & (dg <= 0)).sum()),
                        any_worse=int(((dx > 1e-12) | (dg > 0)).sum()))
    return dict(n=len(rows), gated=sum(r['activated'] for r in rows), arms=out)


def run():
    plan = read(PLAN)
    assert all(sha(Path(f)) == h for f, h in plan['sources'].items())
    ref, archive = read(RETRIEVAL), read(TARGET)['rows']
    common = set(read(CEILING)['synopsis']['Background Textures']['failed_all'])
    groups = dict(clean=[], lead32=[], lead16=[], lead16_common_failures=[])
    for r in ref['clean']:
        groups['clean'].append(dict(episode=r['episode'], task=r['task'], **evaluate(r['blocks'], r['demonstrated'])))
    for key, r in ref['plus'].items():
        a = archive[key]
        assert r['seed'] == a['seed'] and r['physics'] == a['exact_physics'] and r['blocks']['native'] == a['blocks']['ood']
        row = dict(case=a['case'], task=r['task'], **evaluate(r['blocks'], a['blocks']['clean']))
        groups[f"lead{r['lead']}"].append(row)
        if r['lead'] == 16 and a['case'] in common:
            groups['lead16_common_failures'].append(row)
    assert [len(v) for v in groups.values()] == [20, 40, 40, 23]
    stats = {group: summarize(rows) for group, rows in groups.items()}
    write(HERE / 'completed.json', dict(plan_sha256=sha(PLAN), stats=stats, groups=groups,
          new_rollouts=0, weights_updated=0, plus_fit_inputs=0))
    for group, summary in stats.items():
        print(group, summary['n'], 'gated', summary['gated'], {k: tuple(v[x] for x in ('xyz', 'grip', 'both_better', 'any_worse'))
              for k, v in summary['arms'].items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[p.parse_args().stage]()
