"""Test a causal agreement filter on archived clean-reference retrieval actions."""

import argparse
from pathlib import Path

import numpy as np

from analyze import ACTIONS, BASE, ROOT, read, sha, write


RETRIEVAL = BASE / 'v440_clean_patch_memory_retrieval/verified.json'
PLAN = ROOT / 'temporal_plan.json'
ARMS = ('native', 'current_only', 'half_current', 'history_agreement', 'other_texture_history')


def projected(reference_delta, now_delta):
    direction = reference_delta.mean(axis=0)
    norm = np.linalg.norm(direction)
    if norm < 1e-8:
        return np.zeros_like(now_delta)
    unit = direction / norm
    return np.maximum(now_delta @ unit, 0.)[:, None] * unit[None, :]


def freeze():
    fixture = np.array([[0., -1, 0], [1., 0, 0], [-1., 0, 0]])
    past = np.tile(np.array([1., 0, 0]), (3, 1))
    np.testing.assert_array_equal(projected(past, fixture), [[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    p = read(RETRIEVAL)
    assert len(p['plus']) == 80 and p['bank_train_episodes'] == 60
    write(PLAN, dict(sources={str(f): sha(f) for f in (ROOT / 'temporal.py', RETRIEVAL, ACTIONS, ROOT/'completed.json')},
        hypothesis='A correction computed at the current observation helps more if its direction agrees with the same clean-retrieval correction from an earlier observation.',
        method='Keep only positive projection of current first-four-step XYZ correction onto the mean direction at the earlier stage; keep original remaining channels.',
        controls='Raw native and matched correction, halve current correction, and reuse a different texture at the same initial state as the history.',
        timeline='Earlier observation is lead32, current is lead16 on same archived sequence. Compute each correction from Plus observation and original clean demonstration bank; matched clean plans score only.',
        clean_eligibility='Unavailable. No contiguous historical retrieval plans in independent clean demonstrations. Fixed-state development comparison only.',
        arms=ARMS, updates=0, plus_fit_inputs=0, scored_rollouts=0))


def run():
    p = read(PLAN)
    assert all(sha(Path(file)) == h for file, h in p['sources'].items())
    r = read(RETRIEVAL)['plus']
    gold = read(ACTIONS)['rows']
    readback = {e['case']: e for e in read(ROOT/'completed.json')['rows']}
    siblings = {}
    for case in readback:
        key = case.split('_')
        assert key[2] == 'c1' and key[3] in ('v0', 'v1')
        key[3] = 'v1' if key[3] == 'v0' else 'v0'
        siblings[case] = '_'.join(key)
    results = []
    for case, state in readback.items():
        q = r[f'{case}:16']
        old = gold[f'{case}:16']
        assert q['seed'] == old['seed'] and q['physics'] == old['exact_physics']
        assert q['blocks']['native'] == old['blocks']['ood']
        earlier, alternate = (r[f'{key}:32'] for key in (case, siblings[case]))
        assert earlier['physics'] == alternate['physics'] and earlier['seed'] == alternate['seed']
        target = np.asarray(old['blocks']['clean'])[:4, :3]
        native = np.asarray(q['blocks']['native'])[:4, :3]

        def correction(row):
            return (np.asarray(row['blocks']['matched_patch']) - np.asarray(row['blocks']['native']))[:4, :3]

        now = correction(q)
        previous = correction(earlier)
        other = correction(alternate)
        arms = (native, native + now, native + .5 * now, native + projected(previous, now), native + projected(other, now))
        scores = {a: float(np.sqrt(np.mean((x.clip(-1, 1) - target)**2))) for a, x in zip(ARMS, arms, strict=True)}
        results.append(dict(case=case, task=state['task'], hard=state['all_policies_failed'], scores=scores))
    assert len(results) == 40
    summary = {}
    for name, sample in (('all', results), ('common_failures', [r for r in results if r['hard']])):
        values = {a: np.asarray([r['scores'][a] for r in sample]) for a in ARMS}
        summary[name] = {a: dict(mean=float(x.mean()), lower_than_native=int((x < values['native'] - 1e-12).sum()),
                                higher_than_native=int((x > values['native'] + 1e-12).sum())) for a, x in values.items()}
    write(ROOT / 'temporal_completed.json', dict(plan_sha256=sha(PLAN), summary=summary, rows=results,
          independent_clean_validation_available=False, updates=0, new_rollouts=0))
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().stage]()
