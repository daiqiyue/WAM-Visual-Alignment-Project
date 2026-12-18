"""Evaluate early-close alarms while the demonstration is still open."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MODES = ('frame', 'change', 'joint', 'proprio')


def auc(scores, positive):
    gaps = scores[positive, None] - scores[~positive][None, :]
    return float(((gaps > 0).sum() + 0.5 * (gaps == 0).sum()) / gaps.size) if gaps.size else None


def summarize(rows):
    targets = np.array([r['label'] == 1 for r in rows], dtype=bool)
    outputs = {}
    for mode in MODES:
        votes = np.asarray([r['scores'][mode][1] for r in rows])
        assert votes.shape == targets.shape and np.isin(np.rint(votes * 7), np.arange(8)).all()
        reports = {}
        for minimum in (5, 7):
            active = np.rint(votes * 7) >= minimum
            true, false = int(np.count_nonzero(active & targets)), int(np.count_nonzero(active & ~targets))
            reports[str(minimum)] = dict(correct_closing_alarms=true, false_early_alarms=false,
                                         missed_closing_windows=int(targets.sum()) - true)
        outputs[mode] = dict(auc=auc(votes, targets), decision_points=reports)
    return dict(windows=len(rows), episodes=len({r['episode'] for r in rows}),
                closing=int(targets.sum()), staying_open=int((~targets).sum()), modes=outputs)


def run():
    source = ROOT / 'verified.json'
    raw = source.read_bytes()
    d = json.loads(raw)
    assert d['only_original_clean'] and d['actual_updates'] == d['scored_rollouts'] == 0
    candidates = [r for r in d['rows'] if r['label'] != 2]
    assert all(r['split'] == 'validation' for r in candidates)
    all_states = summarize(candidates)
    ordinary = summarize([r for r in candidates if r['ordinary']])
    tasks = {t: summarize([r for r in candidates if r['task'] == t]) for t in range(10)}
    values = [[tasks[t]['modes'][m]['auc'] for m in MODES] for t in sorted(tasks)]
    complete = np.asarray([x for x in values if all(v is not None for v in x)])
    assert len(complete) > 0
    rng = np.random.default_rng(439)
    indices = rng.integers(len(complete), size=(20_000, len(complete)))
    differences = {}
    for i, label in enumerate(MODES[1:], 1):
        change = complete[:, i] - complete[:, 0]
        differences[label] = dict(task_equal_auc_difference=float(change.mean()),
                                  descriptive_95=np.quantile(change[indices].mean(1), (.025, .975)).tolist())
    output = ROOT / 'open_to_close_readback.json'
    with output.open('x') as stream:
        json.dump(dict(source_sha256=sha256(raw).hexdigest(), original_clean_only=True,
                       task_count_with_two_classes=len(complete), all_waiting=all_states,
                       ordinary_waiting=ordinary, by_task=tasks, versus_frame=differences), stream, indent=2)
        stream.write('\n')
    print('OPEN_TO_CLOSE_READBACK', all_states, differences, flush=True)


if __name__ == '__main__':
    run()
