"""A one-way frozen-policy switch calibrated on original clean state sequences."""

from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLIT = ROOT / 'dataset_split_v3.json'
BANK = HERE / 'state_bank.npz'
FIT = HERE / 'calibration.json'
STRIDE = 8
LAGS = (STRIDE, STRIDE * 2)
FLOORS = np.array([.01] * 3 + [.05] * 6 + [.002] * 2)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def label(instruction):
    return ' '.join(instruction.casefold().split())


def features(proprio):
    states = np.asarray(proprio, dtype=np.float64)
    assert states.ndim == 2 and states.shape[1] == 8 and np.isfinite(states).all()
    axes = Rotation.from_rotvec(states[:, 3:6]).as_matrix()[:, :, :2].reshape(-1, 6)
    return np.concatenate((states[:, :3], axes, states[:, 6:]), axis=1)


def signature(now, lag_one, lag_two):
    return np.concatenate((now, now - lag_one, lag_one - lag_two), axis=-1)


def signatures(episode, stride):
    end = np.arange(LAGS[-1], len(episode), stride)
    return signature(episode[end], episode[end - LAGS[0]], episode[end - LAGS[1]])


class TaskSupport:
    def __init__(self, bank, scale):
        self.scale = scale
        self.tree = cKDTree(bank / scale)

    def score(self, value):
        return self.tree.query(value / self.scale)[0] / np.sqrt(self.scale.size)


def episode_score(scores):
    return float(np.minimum(scores[:-1], scores[1:]).max())


class Gate:
    def __init__(self, rules):
        self.rules = rules
        self.reset()

    def reset(self):
        self.history = deque(maxlen=3)
        self.task = None
        self.previous = None
        self.switched = False
        self.calls = 0

    def observe_feature(self, instruction, state):
        task = label(instruction)
        if self.task is None:
            self.task = task
        assert self.task == task
        support, threshold = self.rules[task]
        self.history.append(state)
        score = None
        if len(self.history) == 3:
            lag_two, lag_one, current = self.history
            score = float(support.score(signature(current, lag_one, lag_two)))
            if self.previous is not None and min(self.previous, score) > threshold:
                self.switched = True
        self.previous = score
        self.calls += 1
        return dict(mode='donor' if self.switched else 'anchor', score=score, threshold=threshold)

    def observe(self, instruction, proprio):
        return self.observe_feature(instruction, features(np.asarray(proprio)[None])[0])


def load_rules():
    fit = read(FIT)
    assert fit['bank_sha256'] == sha(BANK) and fit['source_sha256'] == sha(__file__)
    with np.load(BANK, allow_pickle=False) as archive:
        return {r['instruction']: (TaskSupport(archive[f"bank_{r['task']}"], archive[f"scale_{r['task']}"]),
                                   r['threshold']) for r in fit['tasks']}


def fixture():
    empty = np.zeros(8)
    current = features(empty[None])[0]
    zero = signature(current, current, current)
    support = TaskSupport(zero[None], np.ones_like(zero))
    gate = Gate({'fixture': (support, .1)})
    displaced = empty.copy()
    displaced[0] = 2.
    inputs = (empty, empty, displaced, displaced, empty, empty, empty, empty)
    modes = [gate.observe('fixture', x)['mode'] for x in inputs]
    assert modes == ['anchor'] * 3 + ['donor'] * 5
    gate.reset()
    assert gate.observe('fixture', empty)['mode'] == 'anchor'
    assert gate.calls == 1


def fit():
    import pyarrow.parquet as parquet

    fixture()
    assert not BANK.exists() and not FIT.exists()
    manifest = read(SPLIT)
    source = ROOT / 'phase1/assets' / manifest['repo_id'] / 'data/chunk-000'
    episodes = [r for r in manifest['episodes'] if r['length'] >= 9]
    groups = {kind: [r for r in episodes if r['split'] == kind] for kind in ('train', 'validation')}
    assert len(groups['train']) == 308 and len(groups['validation']) == 71
    assert not ({r['episode_index'] for r in groups['train']} & {r['episode_index'] for r in groups['validation']})
    data, inputs = {}, {}

    def load(row):
        index = row['episode_index']
        path = source / f'episode_{index:06d}.parquet'
        table = parquet.read_table(path, columns=['observation.state', 'frame_index'])
        assert np.array_equal(table['frame_index'].to_numpy(), np.arange(row['length']))
        value = features(table['observation.state'].to_pylist())
        assert len(value) > LAGS[-1] + STRIDE
        inputs[index] = sha(path)
        return value

    tasks = []
    for task in range(10):
        trains = [r for r in groups['train'] if r['task_index'] == task]
        ordered = sorted(trains, key=lambda r: hashlib.sha256(f"v425:{r['episode_index']}".encode()).hexdigest())
        calibration, training = ordered[::4], [r for i, r in enumerate(ordered) if i % 4]
        validation = [r for r in groups['validation'] if r['task_index'] == task]
        names = {label(r['instruction']) for r in ordered + validation}
        assert len(names) == 1
        bank = np.concatenate([signatures(load(r), 1) for r in training]).astype(np.float32)
        floors = np.concatenate((FLOORS, FLOORS / 2, FLOORS / 2))
        scale = np.maximum(bank.std(axis=0, dtype=np.float64), floors)
        support = TaskSupport(bank, scale)

        def measure(rows):
            return {r['episode_index']: episode_score(support.score(signatures(load(r), STRIDE))) for r in rows}

        calibration_scores = measure(calibration)
        threshold = max(calibration_scores.values())
        held = measure(validation)
        tasks.append(dict(task=task, instruction=names.pop(), fit_ids=[r['episode_index'] for r in training],
                          threshold=threshold, calibration_scores=calibration_scores, held_scores=held,
                          held_triggers=[i for i, value in held.items() if value > threshold], bank_windows=len(bank)))
        data[f'bank_{task}'], data[f'scale_{task}'] = bank, scale
    assert len(inputs) == 379
    with BANK.open('xb') as stream:
        np.savez_compressed(stream, **data)
    write_new(FIT, dict(source_sha256=sha(__file__), split_sha256=sha(SPLIT), bank_sha256=sha(BANK),
                        original_dataset=manifest['repo_id'], revision=manifest['revision'],
                        threshold_rule='maximum calibration episode score, each the maximum of two adjacent novelty minima',
                        fit_pose_stride=1, replay_pose_stride=STRIDE, lags=LAGS,
                        inputs_sha256=inputs, plus_inputs=0, optimizer_updates=0, tasks=tasks))
    print('CLEAN_STATE_SUPPORT_FIT', sum(len(t['fit_ids']) for t in tasks),
          sum(len(t['calibration_scores']) for t in tasks), sum(len(t['held_scores']) for t in tasks),
          sum(len(t['held_triggers']) for t in tasks), sum(t['bank_windows'] for t in tasks), flush=True)


if __name__ == '__main__':
    fit()
