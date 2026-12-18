"""Recompute the frozen region readout metrics from saved probabilities."""

import subprocess
import sys

import numpy as np

from v33.common import digest, now, sha, write
from .region_probe import BASE, MODELS, PLAN, read, target, tests


def audit(job):
    end = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode,ElapsedRaw'],
                                  text=True).strip().split('|')
    assert end[:3] == [job, 'COMPLETED', '0:0']
    plan = read(PLAN)
    source = BASE / f'REGION_{job}' / 'completed.json'
    report = read(source)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(p) == h for p, h in plan['sources'].items()) and plan['tests'] == tests()
    assert report['plan'] == plan['identity_sha256'] and report['job'] == job and report['policy_frozen']
    assert report['new_rollouts'] == report['policy_updates'] == 0
    for split, name in (('train', 'training'), ('validation', 'validation')):
        episodes = {r['window']['episode_index'] for r in plan['rows'][split]}
        assert len(episodes) == len(plan['rows'][split]) == report[f'{name}_episode_count']
    assert not {r['window']['episode_index'] for r in plan['rows']['train']} & {
        r['window']['episode_index'] for r in plan['rows']['validation']}
    tasks = np.asarray([r['window']['task_index'] for r in plan['rows']['validation']])
    labels = np.stack([target(r['points']) for r in plan['rows']['validation']])
    losses, scores = {}, {}
    for name in MODELS:
        result = report['scores'][name]
        log_prob = np.asarray(result['log_prob'])
        assert log_prob.shape == labels.shape and np.isfinite(log_prob).all()
        probability = np.exp(log_prob)
        assert np.allclose(probability.sum(axis=1), 1)
        loss = -(labels * log_prob).sum(axis=1)
        assert np.allclose(loss, result['per_episode_nll']) and np.isclose(loss.mean(), result['mean_nll'])
        losses[name] = loss
        scores[name] = dict(mean_nll=float(loss.mean()), by_task={int(t): dict(episodes=int((tasks == t).sum()),
                                  nll=float(loss[tasks == t].mean())) for t in sorted(set(tasks))})
    pairs = losses[MODELS[-1]] - losses[MODELS[0]]
    b = np.random.default_rng(15701).integers(0, len(pairs), (20000, len(pairs)))
    bounds = np.quantile(pairs[b].mean(axis=1), [.025, .975])
    out = BASE / 'region_verified.json'
    assert not out.exists()
    write(out, dict(utc=now(), job=job, gpu_seconds=int(end[3]), scores=scores, primary_delta=float(pairs.mean()),
                    episode_bootstrap_95=bounds.tolist(), source_sha256=sha(source), policy_updates=0, new_rollouts=0))
    print(scores, bounds.tolist(), flush=True)


if __name__ == '__main__':
    audit(sys.argv[1])
