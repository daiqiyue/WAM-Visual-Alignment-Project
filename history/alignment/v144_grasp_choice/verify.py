"""Recompute held-out choice scores and paired uncertainty from saved logits."""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    submitted = read(BASE / 'GPU_submission.json')
    job = submitted['job']
    state = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode'], text=True)
    assert state.strip() == f'{job}|COMPLETED|0:0'
    plan_path = BASE / 'plan.json'
    plan = read(plan_path)
    assert plan['identity_sha256'] == submitted['plan'] and plan['qualified_support']
    assert all(sha(p) == h for p, h in plan['sources'].items())
    raw = BASE / f'GPU_{job}/completed.json'
    report = read(raw)
    assert report['status'] == 'clean_frozen_grasp_choice_complete' and report['plan_sha256'] == plan['identity_sha256']
    assert report['model_unchanged'] and report['Plus_frames'] == report['policy_updates'] == report['rollouts'] == 0
    for split in ('train', 'validation'):
        expected = [(j, window, 1-side, choice['pose_logit'][side]) for j, choice in enumerate(plan['cases'][split])
                    for side, window in enumerate(choice['windows'])]
        actual = [(r['pair'], r['window'], r['correct_class'], r['pose_logit']) for r in report[split]]
        assert expected == actual
    held = report['validation']
    truth = np.array([r['correct_class'] for r in held])
    correct, metrics = {}, {}
    for arm, contains in report['metrics'].items():
        logits = np.array(contains['logits'])
        assert logits.shape == truth.shape and np.isfinite(logits).all()
        result = correct[arm] = (logits > 0) == truth
        key = ('correct', 'examples', 'both_choices_correct', 'log_loss')
        values = (int(result.sum()), len(result), int(result.reshape(-1, 2).all(axis=1).sum()),
                  float((np.logaddexp(0, logits) - truth * logits).mean()))
        assert dict(zip(key, values, strict=True)) == {k: contains[k] for k in key}
        metrics[arm] = dict(zip(key, values, strict=True))
    outcomes = correct['pose_and_vision'].astype(int) - correct['pose'].astype(int)
    grouped = defaultdict(list)
    for row, delta in zip(held, outcomes, strict=True):
        grouped[row['window']['episode_index']].append(delta)
    per_episode = np.array([np.mean(group) for group in grouped.values()])
    rnd = np.random.default_rng(144)
    resampling = per_episode[rnd.integers(len(per_episode), size=(10000, len(per_episode)))].mean(axis=1)
    # Choice pairs share candidate positions, so the descriptive episode interval is not a significance test.
    summary = dict(utc=datetime.now(timezone.utc).isoformat(), job=job, heldout_episodes=len(grouped),
                   independent_clean_only=True, policy_updates=0, rollouts=0, metrics=metrics,
                   paired_improvements=int((outcomes>0).sum()), paired_degradations=int((outcomes<0).sum()),
                   episode_mean_delta=float(per_episode.mean()), descriptive_episode_interval=np.quantile(resampling, [.025, .975]).tolist(),
                   source={str(p): sha(p) for p in (plan_path,raw,Path(__file__))})
    with (BASE / 'verified.json').open('x') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    print(summary, flush=True)


if __name__ == '__main__':
    main()
