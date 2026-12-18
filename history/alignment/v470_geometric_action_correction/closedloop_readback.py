"""Check how fixed-state geometric corrections relate to actual paired outcomes."""

from pathlib import Path

from v33.common import sha, write
from v467_projected_grasp_background import evaluate

from . import analyze


def run():
    locked = evaluate.checked()
    geometry = analyze.ROOT / 'exterior.json'
    direct = evaluate.ROOT / 'verified.json'
    geo, live = (analyze.read(f) for f in (geometry, direct))
    assert live['plan'] == locked['identity_sha256'] and live['new_optimizer_updates'] == 0
    assert all(sha(f) == h for f, h in live['sources'].items())
    assert all(sha(f) == h for f, h in geo['sources'].items())
    traces = {(r['case'],r['lead']):r for r in geo['rows']}
    common = live['rows']
    assert set(traces) == {(case,lead) for case in common for lead in (32,16)} and len(common) == 40
    scores = {}
    for arm in evaluate.ARMS:
        table = {}
        for lead in (32,16):
            counts, rows = {}, []
            for key, trial in common.items():
                effect = traces[key,lead]['arms'][arm]
                native, tested = trial['native'], trial[arm]['success']
                result = 'gain' if tested and not native else 'loss' if native and not tested else 'both_success' if native else 'both_fail'
                direction = 'improved' if effect['gain'] > 0 else 'worsened' if effect['gain'] < 0 else 'equal'
                counts.setdefault(result, dict(improved=0, worsened=0, equal=0))[direction] += 1
                rows.append(dict(case=key, control=result, fixed_state_direction=direction, fixed_state_gain_mse=effect['gain']))
            table[lead] = dict(counts=counts, rows=rows)
        scores[arm] = table
    target = analyze.ROOT / 'closedloop_correspondence.json'
    assert not target.exists()
    write(target, dict(sources={str(f):sha(f) for f in (geometry, direct, Path(__file__))}, cases=len(common),
                       position='First four physical XYZ commands on fixed frames versus full simulator episode.',
                       comparisons=scores, no_new_rollouts=True, no_fitting=True))
    print('GEOMETRY_DIRECT_OUTCOME_RECONCILED', {a:{t:v['counts'] for t,v in d.items()} for a,d in scores.items()}, flush=True)


if __name__ == '__main__':
    run()
