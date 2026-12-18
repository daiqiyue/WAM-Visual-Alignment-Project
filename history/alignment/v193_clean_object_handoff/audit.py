"""Recompute the frozen handoff probe from saved original-clean features."""

import sys

import numpy as np

from . import mine, probe
from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done


def main(job):
    slurm_done(job)
    p = mine.read(probe.PLAN)
    source = mine.BASE / f'GPU_{job}'
    evidence = source / 'completed.json'
    raw = mine.read(evidence)
    assert raw['job'] == job and raw['plan'] == p['identity_sha256']
    assert raw['all_parameters_unchanged'] and raw['no_future_input'] and raw['original_clean_only']
    assert raw['new_rollouts'] == raw['policy_updates'] == 0
    path = source / 'features.npz'
    assert sha(path) == raw['feature_sha256']
    groups = {}
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {f'{split}_{key}' for split in p['samples'] for key in (*probe.ARMS, 'targets')}
        for split, rows in p['samples'].items():
            groups[split] = {name: arrays[f'{split}_{name}'] for name in (*probe.ARMS,'targets')}
            assert np.array_equal(groups[split]['targets'], [w['target'] for r in rows for w in r['windows']])
            assert all(len(x) == 2*len(rows) and np.isfinite(x).all() for x in groups[split].values())
    prediction = probe.fit(groups)
    for name, values in prediction.items():
        np.testing.assert_allclose(values, raw['probabilities'][name], atol=1e-10, rtol=0)
    metrics = probe.summarize(prediction, p['samples']['validation'])
    contrasts = {}
    rng = np.random.default_rng(1932026)
    for control in ('task_clock','proprio_history','current_memory'):
        delta = np.asarray(metrics['causal_memory']['paired_error']) - metrics[control]['paired_error']
        boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
        contrasts[control] = dict(causal_minus_control=float(delta.mean()), episode_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
    destination = mine.BASE / 'verified_probe.json'
    assert not destination.exists()
    write(destination, dict(utc=now(), job=job, source_sha256=sha(evidence), plan=p['identity_sha256'],
                            metrics=metrics, pairs=len(p['samples']['validation']), causal_contrasts=contrasts,
                            inference_scope='Frozen clean predictions, no closed-loop evidence', new_rollouts=0, policy_updates=0))
    print(contrasts, flush=True)


if __name__=='__main__':
    main(sys.argv[1])
