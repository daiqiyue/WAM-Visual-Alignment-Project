"""Check if a causal geometric dose concentrates near clean grasp approach."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write
from v465_geometry_close_timing import probe as previous


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
HOLD = previous.ROOT / 'verified.json'
OFFSETS = (-32, -16, -8, 0, 8, 16, 32)
LAG = 8
ARMS = ('always', 'distance', 'distance_and_approach')
read = previous.read


def weights(now, prior):
    factor = np.clip(2 - now, 0, 1)
    return dict(always=np.ones_like(now), distance=factor,
                distance_and_approach=factor * (now < prior))


def freeze():
    assert not PLAN.exists()
    source, result, support = map(read, (previous.PLAN, HOLD, previous.SUPPORT))
    assert result['plan'] == source['identity'] and len(result['rows']) == len(source['held']) == 71
    assert result['plus_inputs'] == result['optimizer_updates'] == 0 and support['training_reference_count'] == 308
    current = np.asarray([.5, 1.5, 3, .9])
    out = weights(current, np.asarray([1., 1., 4., 1.]))
    assert np.array_equal(out['distance'], [1., .5, 0., 1.])
    assert np.array_equal(out['distance_and_approach'], [1., 0., 0., 1.])
    inputs = (Path(__file__), Path(previous.__file__), previous.PLAN, HOLD, previous.SUPPORT,
              previous.REFERENCE, Path(previous.geometry.__file__), Path(previous.geometry.prior.__file__))
    plan = dict(sources={str(f):sha(f) for f in inputs}, offsets=OFFSETS, lag=LAG, arms=ARMS,
                dose='clip(2 - normalized ellipsoid distance, 0, 1); variant also requires decreasing distance over 8 frames.',
                metric='Fraction of nominal attention boost retained for each first clean sustained grasp phase.',
                inference='Current and at most eight-step-old end-effector XYZ and task; future event only for offline indexing.',
                plus_inputs=0, optimizer_updates=0, rollouts=0)
    plan['identity'] = digest(plan)
    write(PLAN, plan)
    print('GRASP_ATTENTION_TIMING_LOCKED', plan['identity'], flush=True)


def run():
    plan = read(PLAN)
    assert plan['identity'] == digest({k:v for k,v in plan.items() if k != 'identity'})
    assert all(sha(f) == h for f, h in plan['sources'].items())
    reference = {r['episode']:r for r in read(previous.REFERENCE)['rows']}
    checked_pre = {r['episode']:r['band_distances'] for r in read(HOLD)['rows']}
    regions = read(previous.SUPPORT)['per_task_regions']
    cohort = read(previous.PLAN)['held']
    rows, missing = [], []
    for spec in cohort:
        data = Path(spec['parquet'])
        assert sha(data) == spec['sha256']
        xyz, actions = previous.geometry.prior.load_episode(data, spec['length'])
        event = previous.geometry.first_approach(actions)
        ref = reference[spec['episode']]
        assert event == ref['close_step'] and np.array_equal(xyz[event, :3], ref['close_position'])
        d = previous.distance(regions[str(spec['task'])], xyz[:, :3])
        np.testing.assert_array_equal(d[:event+1], checked_pre[spec['episode']])
        for phase in plan['offsets']:
            t = event + phase
            if t < plan['lag'] or t >= len(d):
                missing.append(dict(episode=spec['episode'], offset=phase))
                continue
            past = d[t - plan['lag']]
            dose = weights(d[t], past)
            rows.append(dict(episode=spec['episode'], task=spec['task'], offset=phase, current_distance=float(d[t]),
                             last_replan_distance=float(past), dose={k:float(v) for k,v in dose.items()}))
    assert len(rows) + len(missing) == len(cohort) * len(plan['offsets'])
    result = {}
    for phase in plan['offsets']:
        group = [r for r in rows if r['offset'] == phase]
        result[phase] = {arm:dict(episodes=len(group), active=sum(r['dose'][arm] > 0 for r in group),
                                 mean_dose=float(np.mean([r['dose'][arm] for r in group]))) for arm in plan['arms']}
    out = ROOT / 'verified.json'
    assert not out.exists()
    write(out, dict(plan=plan['identity'], rows=rows, missing=missing, result=result,
                    plus_inputs=0, optimizer_updates=0, rollouts=0))
    print('GRASP_ATTENTION_TIMING_MEASURED', result, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze':freeze, 'run':run}[cli.parse_args().stage]()
