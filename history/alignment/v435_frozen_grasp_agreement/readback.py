"""Inspect clean-only grasp timing and paired errors after the independent audit."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
ARMS = ('anchor', 'donor', 'gripper_only', 'translation_and_gripper')


def read(path):
    return json.loads(path.read_text())


def grip_threshold(stats):
    if not stats.get('mask', [True] * 7)[6]:
        return 0.5
    low, high = (stats[k][6] for k in ('min', 'max'))
    assert high > low
    return 2 * (0.5 - low) / (high - low) - 1


def collect(row, threshold):
    spec = row['spec']
    commands = np.asarray(row['predictions'])[:, :4]
    target = np.asarray(row['target'])[:4]
    pred_close = commands[..., 6] < threshold
    want_close = target[:, 6] < threshold
    metrics = np.stack(((pred_close & ~want_close).sum(axis=1), (~pred_close & want_close).sum(axis=1),
                        np.abs(commands[..., :3] - target[:, :3]).mean(axis=(1, 2))))
    when = np.where(pred_close.any(axis=1), pred_close.argmax(axis=1), 4)
    return dict(episode=spec['episode_index'], frame=spec['frame'], event=spec['event'],
                regular=spec['regular'], triggered=row['changed'], metrics=metrics,
                first_planned_close=when, required_close=bool(want_close.any()))


def summarize(rows, rng):
    if not rows:
        return dict(windows=0, episodes=0)
    by_episode = defaultdict(list)
    for row in rows:
        by_episode[row['episode']].append(row['metrics'])
    stats = np.stack([np.mean(e, axis=0) for e in by_episode.values()])
    average = stats.mean(axis=0)
    filled = np.array([r['first_planned_close'] for r in rows])
    exact = (filled == 2).sum(axis=0)
    reported = {}
    for index, arm in enumerate(ARMS):
        result = dict(
            premature_close_per_window=float(average[0, index]),
            missed_close_per_window=float(average[1, index]),
            translation_mae=float(average[2, index]),
            planned_close_at_index_2=int(exact[index]),
        )
        if index:
            difference = stats[:, :, index] - stats[:, :, 0]
            counts = difference[:, :2].sum(axis=1)
            draws = rng.integers(len(stats), size=(20_000, len(stats)))
            drift = difference[:, 2]
            result.update(
                gripper_error_delta=float(counts.mean()),
                gripper_episode_bootstrap_95=np.quantile(counts[draws].mean(axis=1), (0.025, 0.975)).tolist(),
                xyz_error_delta=float(drift.mean()),
                translation_episode_bootstrap_95=np.quantile(drift[draws].mean(axis=1), (0.025, 0.975)).tolist(),
                grip_error_episodes_improved=int((counts < 0).sum()),
                grip_error_episodes_worsened=int((counts > 0).sum()),
            )
        reported[arm] = result
    return dict(episodes=len(stats), windows=len(rows), triggered=sum(r['triggered'] for r in rows),
                all_open_expert_windows=sum(not r['required_close'] for r in rows), metrics=reported)


def run(job):
    review = ROOT / 'verified.json'
    result = read(review)
    source = ROOT / f'GPU_{job}/completed.json'
    assert sha256(source.read_bytes()).hexdigest() == result['source_sha256'] and result['only_original_clean']
    packet = read(source)
    assert packet['endpoints_exact'] and packet['new_updates'] == packet['plus_inputs'] == 0
    threshold = grip_threshold(packet['action_stats'])
    rows = [collect(row, threshold) for row in packet['rows']]
    assert len(rows) == 212 and len({r['episode'] for r in rows}) == 71
    rng = np.random.default_rng(435)
    groups = {
        'ordinary': [r for r in rows if r['regular']],
        'grasp_transition': [r for r in rows if r['event']],
        'triggered': [r for r in rows if r['triggered']],
        'ordinary_open_throughout_first_four': [r for r in rows if r['regular'] and not r['required_close']],
    }
    assert len(groups['ordinary']) == 142 and len(groups['grasp_transition']) == 71
    summaries = {label: summarize(selection, rng) for label, selection in groups.items()}
    target = ROOT / 'timing_readback.json'
    with target.open('x') as stream:
        json.dump(dict(original_clean_validation_only=True, new_model_updates=0, new_plus_scores=0,
                       source_sha256=result['source_sha256'], groups=summaries), stream, indent=2)
        stream.write('\n')
    print('CLEAN_GRASP_TIMING_READBACK', {k:(v['windows'], v.get('triggered')) for k,v in summaries.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('job')
    run(parser.parse_args().job)
