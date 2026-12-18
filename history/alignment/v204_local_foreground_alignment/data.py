"""Lock local object/non-object token comparisons from the original clean split."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v124_future_noise_medoid import screen as policy
from v166_clean_object_motion_readout.probe import read, slurm_done
from v201_clean_foreground_support import masks


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
GRID = 14
VIEWS = ('image', 'wrist_image')
PER_EPISODE = 6
MAX_PAIRS = 16
MIN_FRACTION = .05
REGULARIZATION = .05
SEED = 20401
DIM = 64
SHIFT = (5, 7)
yx = np.stack(np.unravel_index(np.arange(GRID**2), (GRID, GRID)), axis=-1)
distance = np.square(yx[:, None] - yx).sum(axis=-1)


def token_pairs(grid, key):
    positive = np.flatnonzero(grid >= MIN_FRACTION)
    negative = grid == 0
    ranked = sorted(positive, key=lambda tile: digest([key, int(tile)]))
    pairs = []
    for tile in ranked:
        foils = np.flatnonzero(negative & (distance[tile] <= 5))
        if not len(foils):
            continue
        match = min(foils, key=lambda j: (int(distance[tile, j]), digest([key, int(tile), int(j)])))
        pairs.append([int(tile), int(match), float(grid[tile])])
        if len(pairs) == MAX_PAIRS:
            break
    return pairs


def self_test():
    blob = np.zeros(196)
    blob[6*14 + 6:6*14 + 9] = [.1, .9, .2]
    pairs = token_pairs(blob, [1, 2])
    assert len(pairs) == 3
    assert all(blob[i] == w and blob[j] == 0 and distance[i, j] == 1 for i, j, w in pairs)
    assert not token_pairs(np.ones(196), [1, 2])
    assert pairs == token_pairs(blob, [1, 2])


def lock(label_job):
    self_test()
    slurm_done(label_job)
    rescue = masks.BASE / 'endpoint_rescue_submission.json'
    assert read(rescue)['audit'] == label_job
    confirmation = masks.BASE / 'verified.json'
    proof = read(confirmation)
    assert proof['original_clean_only'] and proof['policy_updates'] == proof['new_policy_rollouts'] == 0
    assert proof['plan'] == masks.checked()['identity_sha256']
    split_file = ROOT / 'dataset_split_v3.json'
    episodes = {e['episode_index']: e for e in read(split_file)['episodes']}
    training = policy.checked()
    sources = [Path(__file__), BASE/'extract.py', BASE/'fit.py', BASE/'EXTRACT_GPU.sbatch',
               BASE/'FIT_CPU.sbatch', confirmation, rescue, split_file, policy.PLAN]
    all_windows = {}
    for ref, checksum in proof['sources'].items():
        assert sha(ref) == checksum
        record = read(ref)
        assert record['plan'] == proof['plan'] and sha(record['coverage']) == record['coverage_sha256']
        sources.extend((Path(ref), Path(record['coverage'])))
        with np.load(record['coverage'], allow_pickle=False) as archive:
            grids = archive['coverage']
        assert grids.shape == (len(record['rows']), 196)
        for row, grid in zip(record['rows'], grids, strict=True):
            episode, frame = row['episode'], row['frame']
            assert episodes[episode]['split'] == row['split']
            assert episodes[episode]['task_index'] == record['task']
            views = all_windows.setdefault((episode, frame), {})
            camera = VIEWS.index(row['camera'])
            if camera not in views:
                views[camera] = grid.copy()
            else:
                np.maximum(views[camera], grid, out=views[camera])
    by_episode = defaultdict(list)
    for (episode, frame), views in all_windows.items():
        objects = episodes[episode]
        assert frame+8 <= objects['length']
        paired = {str(v): token_pairs(grid.astype(np.float64)/65535, [episode, frame, v]) for v, grid in views.items()}
        paired = {v: pairs for v, pairs in paired.items() if pairs}
        if paired:
            by_episode[episode].append(dict(window=dict(episode_index=episode, frame=frame,
                       task_index=objects['task_index'], split=objects['split']), pairs=paired))
    rows = dict(train=[], validation=[])
    for episode, samples in sorted(by_episode.items()):
        # Spread exposure over the ordered demonstration instead of oversampling
        # a long stationary segment or selecting by the visual model's outputs.
        samples.sort(key=lambda r: r['window']['frame'])
        segments = np.array_split(np.arange(len(samples)), min(PER_EPISODE, len(samples)))
        for indices in segments:
            ix = min(indices, key=lambda i: digest([204, samples[i]['window']]))
            record = samples[ix]
            rows[record['window']['split']].append(record)
    coverage = {part: dict(windows=len(seq), episodes=len({r['window']['episode_index'] for r in seq}),
                           tasks=sorted({r['window']['task_index'] for r in seq}),
                           pairs=sum(len(pairs) for r in seq for pairs in r['pairs'].values())) for part, seq in rows.items()}
    assert not ({r['window']['episode_index'] for r in rows['train']} & {r['window']['episode_index'] for r in rows['validation']})
    assert all(c['tasks'] == list(range(10)) for c in coverage.values()), coverage
    plan = dict(utc=now(), original_clean_only=True, outside_images=0, calibration_on_validation=False,
                checkpoint_sha256=training['checkpoint_sha256'], coverage=coverage, rows=rows,
                seed=SEED, dimension=DIM, shift_yx=list(SHIFT), ridge=REGULARIZATION,
                source_sha256={str(f):sha(f) for f in sources})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print(coverage, flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert plan['original_clean_only'] and plan['outside_images']==0 and not plan['calibration_on_validation']
    assert all(sha(f)==h for f,h in plan['source_sha256'].items())
    return plan


if __name__ == '__main__':
    import sys

    lock(sys.argv[1])
