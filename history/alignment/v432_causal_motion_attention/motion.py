"""Build a causal external-camera motion prior from successive real observations."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v426_periodic_context_guard import periodic


BASE = Path(__file__).resolve().parent
BANK = BASE / 'calibration.json'
BLOCK = 8
GRID = 14
LOG_ODDS = float(np.log(1.5))


def innovation(previous, current):
    import cv2

    assert previous.shape == current.shape == (256, 256, 3) and previous.dtype == current.dtype == np.uint8
    delta = current.astype(np.float32) - previous
    offset = np.median(delta.reshape(-1, 3), axis=0)
    residual = cv2.GaussianBlur(delta - offset, (9, 9), 2.)
    pixels = np.mean(np.abs(residual), axis=-1)
    return cv2.resize(pixels, (GRID, GRID), interpolation=cv2.INTER_AREA)


def offsets(values, rule):
    shape = (GRID, GRID)
    assert values.shape == shape and np.isfinite(values).all()
    if float(np.median(values)) > rule['maximum_global_median']:
        return np.zeros(shape, dtype=np.float32), True
    score = (values - rule['floor']) / (rule['strong'] - rule['floor'])
    return (LOG_ODDS * np.clip(score, 0., 1.)).astype(np.float32), False


def shifted(weights):
    return np.roll(weights, (GRID // 2, GRID // 2), axis=(0, 1))


def fixture():
    raw = np.full((256, 256, 3), 60, dtype=np.uint8)
    next_ = raw + 25
    assert not innovation(raw, next_).any()
    next_[50:80, 70:110] += 30
    scores = innovation(raw, next_)
    assert scores.max() > 20. and np.median(scores) == 0.
    rule = dict(maximum_global_median=4., floor=2., strong=9.)
    values, veto = offsets(scores, rule)
    assert not veto and 0 < np.count_nonzero(values) < GRID**2/2
    assert (values >= 0.).all() and float(values.max()) <= LOG_ODDS + 1e-7
    np.testing.assert_array_equal(np.sort(values.ravel()), np.sort(shifted(values).ravel()))
    assert not np.array_equal(values, shifted(values))
    assert offsets(np.full_like(scores, 5.), rule)[1]


def fit():
    import cv2

    fixture()
    cv2.setNumThreads(1)
    assert not BANK.exists()
    manifest = periodic.read(periodic.SPLIT)
    root = periodic.ROOT / 'phase1/assets' / manifest['repo_id'] / 'videos/chunk-000/observation.images.image'
    trains, hold = (periodic.episodes(manifest, k) for k in ('train', 'validation'))
    assert (len(trains), len(hold)) == (308, 71)
    assert set(e['episode_index'] for e in trains).isdisjoint(e['episode_index'] for e in hold)

    def episode(row):
        n = row['length']
        windows = sorted({max(BLOCK, int((n-1)*p)) for p in (.2, .45, .7, .9)})
        assert len(windows) == 4
        selected = sorted(set(windows) | {i-BLOCK for i in windows})
        frames = dict(periodic.samples(root / f"episode_{row['episode_index']:06d}.mp4", selected))
        return np.stack([innovation(frames[i-BLOCK], frames[i]) for i in windows])

    bank = {}
    for task in range(10):
        train = [e for e in trains if e['task_index'] == task]
        valid = [e for e in hold if e['task_index'] == task]
        stats = np.stack([episode(e) for e in train])
        median = np.median(stats, axis=(-2, -1))
        high = np.quantile(stats.ravel(), .98)
        floor = max(1., float(np.quantile(stats.ravel(), .85)))
        rule = dict(maximum_global_median=float(median.max() + 1.), floor=floor, strong=max(floor + 1., float(high)))
        held = []
        for example in valid:
            for grid in episode(example):
                values, veto = offsets(grid, rule)
                held.append(dict(episode=example['episode_index'], median=float(np.median(grid)),
                                 cells=int(np.count_nonzero(values)), veto=bool(veto)))
        bank[task] = dict(rule=rule, train_ids=[e['episode_index'] for e in train], held=held)
    instructions = {periodic.label(r['instruction']): r['task_index'] for r in trains + hold}
    assert len(instructions) == 10
    periodic.write_new(BANK, dict(sha256=periodic.sha(__file__), raw_loader_sha256=periodic.sha(periodic.__file__),
                 split_sha256=periodic.sha(periodic.SPLIT), dataset=manifest['repo_id'], revision=manifest['revision'],
                 instructions=instructions, tasks=bank, train_episodes=308, held_episodes=71,
                 new_optimizer_updates=0, plus_inputs=0))
    print('CAUSAL_MOTION_CALIBRATED', 308, 71, sum(row['veto'] for t in bank.values() for row in t['held']), flush=True)


class Motion:
    def __init__(self):
        self.bank = periodic.read(BANK)
        assert self.bank['sha256'] == periodic.sha(__file__) and self.bank['raw_loader_sha256'] == periodic.sha(periodic.__file__)
        assert self.bank['plus_inputs'] == self.bank['new_optimizer_updates'] == 0

    def compute(self, instruction, previous, current):
        task = self.bank['instructions'][periodic.label(instruction)]
        value, veto = offsets(innovation(previous, current), self.bank['tasks'][str(task)]['rule'])
        return value, veto


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('fit', 'fixture'))
    {'fit': fit, 'fixture': fixture}[cli.parse_args().stage]()
