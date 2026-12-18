"""Test blind assignment of the two candidate locations between each pair of clean views."""

import hashlib
import json
from pathlib import Path

import numpy as np

from v33.common import now, write

from .probe import matrix, score_model


BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    report_path = BASE / 'GPU_7197255/completed.json'
    verification_path = BASE / 'verified.json'
    report = json.loads(report_path.read_text())
    verification = json.loads(verification_path.read_text())
    assert verification['source'][str(report_path)] == sha(report_path)
    assert report['Plus_frames'] == report['policy_updates'] == report['rollouts'] == 0
    train, held = report['train'], report['validation']
    for rows in (train, held):
        assert all(a['pair'] == b['pair'] and a['correct_class'] == 1 and b['correct_class'] == 0
                   for a, b in zip(rows[::2], rows[1::2], strict=True))
    comparisons = {}
    for method in ('pose', 'vision', 'pose_and_vision'):
        x, z = (matrix(rows, method) for rows in (train, held))
        x = x[::2] - x[1::2]
        z = z[::2] - z[1::2]
        # Swapping assignments is another encoding of each existing pair.
        prediction = score_model(np.concatenate((x, -x)), z, np.r_[np.ones(len(x)), np.zeros(len(x))])
        comparisons[method] = dict(correct=int((prediction > 0).sum()), count=len(prediction),
                                   log_loss=float(np.logaddexp(0, -prediction).mean()), logits=prediction.tolist())
    ref, new = (np.array(comparisons[name]['logits']) > 0 for name in ('pose', 'pose_and_vision'))
    difference = new.astype(int) - ref.astype(int)
    rng = np.random.default_rng(144)
    boots = difference[rng.integers(len(difference), size=(10000, len(difference)))].mean(1)
    path = BASE / 'paired_assignment.json'
    assert not path.exists()
    write(path, dict(utc=now(), fixed_validation_events_reused=True, exploratory_after_individual_probe=True,
                     scope='The other candidate observation is available only in this clean offline pair test.',
                     training_pairs=len(train)//2, validation_pairs=len(held)//2, metrics=comparisons,
                     wins=int((difference > 0).sum()), losses=int((difference < 0).sum()),
                     interval_scope='Descriptive paired interval; different pairs can share an episode.',
                     paired_interval=np.quantile(boots, [.025, .975]).tolist(),
                     Plus_frames=0, policy_updates=0, rollouts=0,
                     sources={str(p): sha(p) for p in (report_path, verification_path, Path(__file__))}))
    print({key: {k: v for k, v in m.items() if k != 'logits'} for key, m in comparisons.items()}, flush=True)


if __name__ == '__main__':
    run()
