"""Distinguish premature and missed closures in archived visual-alignment arms."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .background_timing_readback import arm_errors, read, summarize


ROOT = Path(__file__).resolve().parent
ENCODERS = ROOT.parent / 'v353_pregrasp_rotation_transfer/verified.json'
SLOTS = ROOT.parent / 'v325_temporal_background_causality/verified.json'


def source_rows(source):
    lock = read(source)
    rows = {}
    for file, identity in lock['sources'].items():
        packet = read(file, identity)
        assert packet['plan'] == lock['plan']
        for key, r in packet['rows'].items():
            assert key not in rows
            rows[key] = r
    assert len(rows) == 80
    return rows


def compare(rows, source, target):
    """Compute equally weighted task differences on matched Plus states."""
    tasks = sorted({row['task'] for row in rows})
    by_task = []
    for task in tasks:
        deltas = []
        for row in rows:
            if row['task'] == task:
                earlier, model = row['plus'][source], row['plus'][target]
                deltas.append([model[k] - earlier[k] for k in ('premature_close', 'missed_close')])
        by_task.append(np.mean(deltas, axis=0))
    values = np.asarray(by_task)
    rng = np.random.default_rng(439)
    samples = rng.integers(len(values), size=(20_000, len(values)))
    result = {}
    for label, x in zip(('premature_close', 'missed_close', 'total_gripper_mismatch'),
                        (values[:, 0], values[:, 1], values.sum(axis=1)), strict=True):
        result[label] = dict(mean=float(x.mean()), task_descriptive_95=np.quantile(x[samples].mean(axis=1), (.025, .975)).tolist())
    return result


def run():
    policy, swap = (source_rows(p) for p in (ENCODERS, SLOTS))
    assert policy.keys() == swap.keys()
    rows = []
    for key, item in sorted(policy.items()):
        comparison = swap[key]
        assert all(item[k] == comparison[k] for k in ('case', 'task', 'lead', 'seed'))
        plans = {k: {view: np.asarray(v, dtype=float) for view, v in arm.items()}
                 for k, arm in item['arms'].items()}
        assert all(v.shape == (8, 7) and np.isfinite(v).all() for arm in plans.values() for v in arm.values())
        clean = plans['common_10k']['clean']
        np.testing.assert_array_equal(clean, comparison['actions']['all'])
        np.testing.assert_array_equal(plans['common_10k']['plus'], comparison['actions']['ood'])
        arms = {view: {k: arm_errors(clean, v[view]) for k, v in plans.items()} for view in ('clean', 'plus')}
        rows.append(dict(case=item['case'], task=item['task'], lead=item['lead'], **arms))
    results = {}
    for lead in (16, 32):
        chosen = [r for r in rows if r['lead'] == lead]
        assert len(chosen) == 40
        view_results = {view: summarize([{'arms': r[view]} for r in chosen], tuple(chosen[0][view]))
                        for view in ('clean', 'plus')}
        results[lead] = dict(views=view_results,
                             versus_matched_native={method: compare(chosen, 'matched_native', method)
                                                    for method in ('spatial_v2', 'spatial_v3')})
    destination = ROOT / 'encoder_timing_readback.json'
    with destination.open('x') as out:
        json.dump(dict(scope='Eight-command disagreement against common_10k clean motion plan at matched state. '
                             'This reference is neither a demonstration label nor evidence of task success.',
                       references={str(p): sha256(p.read_bytes()).hexdigest() for p in (ENCODERS, SLOTS)},
                       new_rollouts=0, new_updates=0, results=results, rows=rows), out, indent=2)
        out.write('\n')
    print('BACKGROUND_ENCODER_TIMING_READBACK', {view:{arm:(v['premature_close'],v['missed_close']) for arm,v in a.items()}
                                                 for view,a in results[16]['views'].items()}, flush=True)


if __name__ == '__main__':
    run()
