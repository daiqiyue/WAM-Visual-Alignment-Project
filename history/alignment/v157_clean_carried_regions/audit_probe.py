"""Verify the actual frozen readout and compare paired validation episodes."""

from collections import defaultdict
import subprocess
import sys

import numpy as np

from v33.common import digest, now, sha, write
from .probe import MODELS, fit, geometry
from .prepare_probe import BASE, PLAN, read


def audit(job):
    raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode,ElapsedRaw'],
                                  text=True).strip().split('|')
    assert raw[:3] == [job, 'COMPLETED', '0:0']
    p = read(PLAN)
    report = BASE / f'PROBE_{job}' / 'completed.json'
    actual = read(report)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(a) == b for a, b in p['sources'].items())
    assert actual['plan'] == p['identity_sha256'] and actual['coverage'] == p['coverage']
    assert actual['GPU_job'] == job and actual['status'] == 'completed_frozen_readout'
    assert all(actual[k] == 0 for k in ('shared_assets_written', 'policy_updates', 'new_rollouts', 'plus_images_read'))
    assert actual['policy_weights_unchanged'] and actual['first_reader_inputs_bitwise_exact']
    for a, b in (('train', 'train'), ('validation', 'validation')):
        for row, expected in zip(actual[a], p['cases'][b]['rows'], strict=True):
            assert row['window'] == expected['window'] and row['correct'] == expected['correct']
            assert row['geometry'] == geometry(expected).tolist()
            assert all(len(row[k]) == 32 and np.isfinite(row[k]).all() for k in ('h17', 'first_reader'))
    val = actual['validation']
    results = fit(actual['train'], val)
    assert all(np.allclose(actual['outputs'][k], value, atol=1e-8, rtol=1e-8) for k, value in results.items())
    target = np.array([i['correct'] for i in val])
    groups = defaultdict(list)
    for i, row in enumerate(val):
        groups[row['window']['episode_index']].append(i)
    metrics, losses = {}, {}
    for key in MODELS:
        logits = np.array(results[key])
        correct = (logits > 0).astype(int) == target
        loss = np.logaddexp(0, logits) - target * logits
        losses[key] = np.array([loss[index].mean() for index in groups.values()])
        metrics[key] = dict(correct=int(correct.sum()), events=len(val), episodes=len(groups),
                            episode_macro_accuracy=float(np.mean([correct[index].mean() for index in groups.values()])),
                            episode_macro_loss=float(losses[key].mean()))
    delta = losses[MODELS[-1]] - losses[MODELS[0]]
    pick = np.random.default_rng(157).integers(0, len(delta), (20000, len(delta)))
    limits = list(map(float, np.quantile(delta[pick].mean(axis=1), [.025, .975])))
    out = BASE / 'probe_verified.json'
    assert not out.exists()
    write(out, dict(utc=now(), job=job, gpu_seconds=int(raw[3]), metrics=metrics, coverage=actual['coverage'],
                    episode_macro_primary_difference=float(delta.mean()), episode_bootstrap_95=limits,
                    model_unchanged=True, policy_updates=0, new_rollouts=0, source_sha256=sha(report)))
    print(metrics, limits, flush=True)


if __name__ == '__main__':
    audit(sys.argv[1])
