"""Define a held-gripper stall detector from unmodified clean demonstrations."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v425_clean_trajectory_switch import gate as dataset


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'calibration.json'
STRIDE = 8
MAX_DISPLACEMENT = .005
DRAW_LIMIT = 2


class Detector:
    def __init__(self, threshold):
        assert threshold >= 3
        self.threshold = threshold
        self.previous_xyz = None
        self.count = 0
        self.draws = 0

    def observe(self, xyz, previous_closed):
        xyz = np.asarray(xyz, dtype=np.float64)
        assert xyz.shape == (3,) and np.isfinite(xyz).all()
        displacement = None if self.previous_xyz is None else float(np.linalg.norm(xyz - self.previous_xyz))
        self.previous_xyz = xyz.copy()
        self.count = self.count + 1 if previous_closed and displacement is not None and displacement <= MAX_DISPLACEMENT else 0
        active = self.count >= self.threshold and self.draws < DRAW_LIMIT
        self.draws += int(active)
        return dict(xyz=xyz.tolist(), displacement=displacement, closed_stall_blocks=self.count, active=active)


def fixture():
    gate = Detector(3)
    origin = [0., 0., 0.]
    assert not gate.observe(origin, False)['active']
    assert not gate.observe(origin, True)['active']
    assert not gate.observe(origin, True)['active']
    assert gate.observe(origin, True)['active']
    assert gate.observe(origin, True)['active']
    assert not gate.observe(origin, True)['active']
    assert gate.observe([.1, 0., 0.], True)['closed_stall_blocks'] == 0
    assert gate.observe([.1, 0., 0.], False)['closed_stall_blocks'] == 0


def episode_maximum(xyz, closed):
    """Take the maximum consecutive stall length over every fixed replan phase."""
    assert len(xyz) == len(closed) and len(xyz) > STRIDE
    score = 0
    for phase in range(STRIDE):
        gate = Detector(3)
        for index in range(phase, len(xyz), STRIDE):
            full_close = index >= STRIDE and bool(closed[index-STRIDE:index].all())
            score = max(score, gate.observe(xyz[index], full_close)['closed_stall_blocks'])
    return score


def main():
    import pyarrow.parquet as pq

    fixture()
    manifest = dataset.read(dataset.SPLIT)
    source = dataset.ROOT / 'phase1/assets' / manifest['repo_id'] / 'data/chunk-000'
    episodes = defaultdict(list)
    for row in manifest['episodes']:
        ep = row['episode_index']
        path = source / f'episode_{ep:06d}.parquet'
        table = pq.read_table(path, columns=['observation.state', 'action', 'frame_index'])
        assert np.array_equal(table['frame_index'].to_numpy(), np.arange(row['length']))
        xyz = np.asarray(table['observation.state'].to_pylist(), dtype=np.float64)[:, :3]
        gripper = np.asarray(table['action'].to_pylist(), dtype=np.float64)[:, 6]
        assert np.isin(gripper, (0., 1.)).all()
        episodes[dataset.label(row['instruction'])].append(dict(episode=ep, split=row['split'],
                    maximum_closed_stall_blocks=episode_maximum(xyz, gripper < .5), sha256=sha(path)))
    counts = Counter(row['split'] for eps in episodes.values() for row in eps)
    assert len(episodes) == 10 and counts == {'train': 308, 'validation': 71}
    rules = {}
    for task, examples in episodes.items():
        maxima = [r['maximum_closed_stall_blocks'] for r in examples if r['split'] == 'train']
        upper = int(np.quantile(maxima, .95, method='higher'))
        rules[task] = max(3, upper + 1)
    validation = [r for task, eps in episodes.items() for r in eps
                  if r['split'] == 'validation' and r['maximum_closed_stall_blocks'] >= rules[task]]
    assert not OUTPUT.exists()
    write(OUTPUT, dict(rules=rules, episodes=dict(episodes), counts=counts, threshold_sha256=sha(__file__),
                       dataset_sha256=sha(dataset.SPLIT), validation_trigger_episodes=[r['episode'] for r in validation],
                       validation_gate=len(validation) <= 4, closed_stall_block_metres=MAX_DISPLACEMENT,
                       max_special_replans=DRAW_LIMIT, no_policy_updates=True))
    print('HELD_STALL_CALIBRATED', counts, rules, 'validation triggers', len(validation), flush=True)


if __name__ == '__main__':
    main()
