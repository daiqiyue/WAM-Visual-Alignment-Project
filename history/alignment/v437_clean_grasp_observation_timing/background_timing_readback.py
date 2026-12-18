"""Re-score archived matched-state background token repairs for gripper timing."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'v325_temporal_background_causality/verified.json'
BASELINE = ROOT.parent / 'v398_texture_rank_routing/development/texture_rank_router'
MAIN = ('ood', 'current_both', 'future_both', 'current_external', 'current_wrist', 'all')


def read(path, identity=None):
    data = Path(path).read_bytes()
    if identity is not None:
        assert sha256(data).hexdigest() == identity, path
    return json.loads(data)


def arm_errors(reference, plan):
    ref, got = reference[:, 6] < .5, plan[:, 6] < .5
    assert np.isin(reference[:, 6], (0, 1)).all() and np.isin(plan[:, 6], (0, 1)).all()
    ref_first = int(ref.argmax()) if ref.any() else len(ref)
    got_first = int(got.argmax()) if got.any() else len(got)
    return dict(missed_close=int((ref & ~got).sum()), premature_close=int((~ref & got).sum()),
                close_offset_error=got_first - ref_first, exact_gripper=bool(np.array_equal(ref, got)),
                xyz_rms=float(np.sqrt(np.mean(np.square(reference[:, :3] - plan[:, :3])))))


def summarize(rows, arms):
    if not rows:
        return {}
    result = {}
    for arm in arms:
        metrics = [row['arms'][arm] for row in rows]
        result[arm] = dict(
            cases=len(rows),
            missed_close=sum(r['missed_close'] for r in metrics),
            premature_close=sum(r['premature_close'] for r in metrics),
            absolute_close_timing_error=float(np.mean([abs(r['close_offset_error']) for r in metrics])),
            exact_gripper=sum(r['exact_gripper'] for r in metrics),
            median_xyz_rms=float(np.median([r['xyz_rms'] for r in metrics])),
        )
    return result


def paired_interval(rows):
    by_task = defaultdict(list)
    for r in rows:
        curr, future = (r['arms'][arm] for arm in ('current_both', 'future_both'))
        amount = lambda values: values['missed_close'] + values['premature_close']
        by_task[r['task']].append(amount(curr) - amount(future))
    effects = np.array([np.mean(g) for g in by_task.values()])
    rng = np.random.default_rng(438)
    draws = effects[rng.integers(len(effects), size=(20_000, len(effects)))].mean(axis=1)
    return dict(current_minus_future_gripper_errors=float(effects.mean()),
                task_descriptive_95=np.quantile(draws, (.025, .975)).tolist(), tasks=len(effects))


def run():
    audited = read(SOURCE)
    assert audited['measured_pairs'] == 80 and audited['optimizer_updates'] == audited['new_rollouts'] == 0
    observations = {}
    for location, checksum in audited['sources'].items():
        packet = read(location, checksum)
        assert packet['plan'] == audited['plan']
        assert packet['new_rollouts'] == packet['optimizer_updates'] == 0
        for key, row in packet['rows'].items():
            assert key not in observations
            observations[key] = row
    assert len(observations) == 80
    historic_paths = [BASELINE / f'verified_shard{i}.json' for i in range(1, 7)]
    history = {r['case_id']: r for p in historic_paths for r in read(p)['rows']}
    assert len(history) == 120
    rows = []
    for key, raw in sorted(observations.items()):
        case = raw['case']
        anchor = history[case]
        assert anchor['category'] == 'Background Textures' and raw['task'] == anchor['task_index']
        plans = {name: np.asarray(p, dtype=float) for name, p in raw['actions'].items()}
        assert all(p.shape == (8, 7) and np.isfinite(p).all() for p in plans.values())
        ref = plans['all']
        close = ref[:, 6] < .5
        assert not close[0]
        for horizon in (4, 8):
            arms = {name: arm_errors(ref[:horizon], plan[:horizon]) for name, plan in plans.items()}
            rows.append(dict(case=case, lead=raw['lead'], horizon=horizon, task=raw['task'],
                             v398_success=bool(anchor['success']), reference_grasp_in_chunk=bool(close[:horizon].any()),
                             arms=arms))
    arms = tuple(rows[0]['arms'])
    ranges = {}
    for lead in (16, 32):
        for horizon in (4, 8):
            chosen = [r for r in rows if r['lead'] == lead and r['horizon'] == horizon]
            assert len(chosen) == 40
            ranges[f'{lead}:{horizon}'] = dict(
                cases=len(chosen),
                all=summarize(chosen, arms),
                v398_failed=summarize([r for r in chosen if not r['v398_success']], arms),
                with_reference_close=summarize([r for r in chosen if r['reference_grasp_in_chunk']], arms),
                current_future_paired=paired_interval(chosen),
            )
    path = ROOT / 'background_timing_readback.json'
    with path.open('x') as out:
        json.dump(dict(scope='Previously exposed, physically matched pre-grasp states and privileged clean-repair actions. '
                             'Diagnostic only. No Plus case or clean twin was used for fitting.',
                       primary_arms=MAIN,
                       sources={str(p): sha256(p.read_bytes()).hexdigest() for p in (SOURCE, *historic_paths)},
                       new_model_updates=0, new_scored_rollouts=0, results=ranges, rows=rows), out, indent=2)
        out.write('\n')
    print('BACKGROUND_GRIPPER_TIMING_READBACK', {k:{a:(z['missed_close'],z['premature_close'],z['exact_gripper'])
                                                  for a,z in v['all'].items() if a in MAIN}
                                                for k,v in ranges.items()}, flush=True)


if __name__ == '__main__':
    run()
