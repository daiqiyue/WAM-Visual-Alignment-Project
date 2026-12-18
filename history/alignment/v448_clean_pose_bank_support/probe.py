"""Qualify physical nearest-reference filtering using only original LIBERO-10 states."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]
SPLIT = WORK / 'dataset_split_v3.json'
DINO_DIR = ROOT.parent / 'v440_clean_patch_memory_retrieval'
PLAN = ROOT / 'plan.json'
TRAIN_FRACTIONS = (0., .25, .50, .75, .90)
HELD_FRACTIONS = (.25, .75)
NBR = 3
MODES = ('sparse_uniform', 'sparse_log_time', 'sparse_physical', 'broad_physical')


def read(file):
    return json.loads(file.read_text())


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def write(file, data):
    with file.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def descriptor(state):
    x = np.asarray(state, dtype=np.float64)
    assert x.shape[-1] == 8 and np.isfinite(x).all()
    opening = np.abs(x[..., 6] - x[..., 7])
    return np.concatenate((x[..., :3], opening[..., None]), axis=-1)


def nearest(query, examples, scale, n=NBR):
    support = np.stack([r['state'] for r in examples])
    assert support.shape == (len(examples), 4) and np.all(scale > 0)
    scores = np.linalg.norm((support - query) / scale, axis=1)
    found = []
    used = set()
    for k in np.argsort(scores, kind='stable'):
        example = examples[int(k)]
        if example['episode'] not in used:
            used.add(example['episode'])
            found.append(int(k))
            if len(found) == n:
                break
    assert len(found) == n
    return found, scores


def data_path(dataset, episode):
    return WORK / 'phase1/assets' / dataset / f'data/chunk-000/episode_{episode:06}.parquet'


def freeze():
    split = read(SPLIT)
    episodes = [r for r in split['episodes'] if r['split'] in ('train', 'validation')]
    assert Counter(r['split'] for r in episodes) == {'train': 308, 'validation': 71}
    paths = [Path(__file__), SPLIT, DINO_DIR/'plan.json', DINO_DIR/'verified.json',
             *[data_path(split['repo_id'], r['episode_index']) for r in episodes]]
    write(PLAN, dict(sources={str(f): sha(f) for f in paths},
        protocol='Check whether original clean demonstration references are compatible in current observed robot position and finger opening.',
        coordinates=('eef_x', 'eef_y', 'eef_z', 'absolute_difference_finger_positions'),
        scale='Separate by task. P90 minus P10 computed from the fixed five state samples per original training episode, floor 1e-4.',
        arms=MODES, train_fractions=TRAIN_FRACTIONS, validation_fractions=HELD_FRACTIONS,
        neighbors=NBR, unique_reference_episodes=True, plus_inputs=0, optimizer_updates=0, scored_rollouts=0,
        reference_predictions='Average first-four demonstrated actions of selected neighbors. Labels enter only proxy scoring.'))


def load_episode(path, rows):
    import pandas as pd

    f = pd.read_parquet(path, columns=['observation.state', 'action'])
    assert len(f) == rows
    states = descriptor(np.stack(f['observation.state']))
    moves = np.stack(f['action']).astype(np.float64)
    assert moves.shape == (rows, 7) and np.isfinite(moves).all() and np.isin(moves[:, 6], [0., 1.]).all()
    return states, moves


def sample(entry, frames, states, actions):
    out = []
    for frame in frames:
        assert 0 <= frame <= len(actions) - 8
        out.append(dict(episode=entry['episode_index'], task=entry['task_index'], frame=frame, state=states[frame],
                        fraction=frame / (len(actions) - 8), action=actions[frame:frame + 4]))
    return out


def measure(items, q):
    a = np.stack([e['action'] for e in items]).mean(axis=0)
    y = q['action']
    xyz = np.sqrt(np.mean((a[:, :3] - y[:, :3])**2))
    grip = np.count_nonzero((a[:, 6] < .5) != (y[:, 6] < .5))
    return dict(xyz=float(xyz), gripper=int(grip))


def run():
    p = read(PLAN)
    assert all(sha(Path(f)) == h for f, h in p['sources'].items())
    split, cached = read(SPLIT), read(DINO_DIR/'plan.json')['roster']
    wanted_train = {r['episode']: r['frame'] for r in cached['train']}
    wanted_dino = {r['episode']: r['frame'] for r in cached['validation']}
    train, sparse, validate, dino_clean = [], [], [], []
    for r in split['episodes']:
        if r['split'] not in ('train', 'validation'):
            continue
        ep, length = r['episode_index'], r['length']
        states, u = load_episode(data_path(split['repo_id'], ep), length)
        if r['split'] == 'train':
            train += sample(r, [int((length - 8)*q) for q in TRAIN_FRACTIONS], states, u)
            if ep in wanted_train:
                sparse += sample(r, [wanted_train[ep]], states, u)
        else:
            validate += sample(r, [int((length-8)*q) for q in HELD_FRACTIONS], states, u)
            if ep in wanted_dino:
                dino_clean += sample(r, [wanted_dino[ep]], states, u)
    assert len(train) == 1540 and len(sparse) == 60 and len(validate) == 142 and len(dino_clean) == 20
    assert not {r['episode'] for r in train} & {r['episode'] for r in validate}

    def by_task(items, task):
        return [r for r in items if r['task'] == task]

    banks, scales = {}, {}
    for task in range(10):
        dense = by_task(train, task)
        small = by_task(sparse, task)
        roster = [r['episode'] for r in cached['train'] if r['task'] == task]
        order = {ep: k for k, ep in enumerate(roster)}
        small.sort(key=lambda r: order[r['episode']])
        lo, hi = np.quantile(np.stack([r['state'] for r in dense]), (.1, .9), axis=0)
        scales[task] = np.maximum(hi - lo, 1e-4)
        banks[task] = (small, dense)
    output = []
    for q in validate:
        small, dense = banks[q['task']]
        n1, d1 = nearest(q['state'], small, scales[q['task']])
        n2, d2 = nearest(q['state'], dense, scales[q['task']])
        by_time = sorted(small, key=lambda item: abs(item['fraction'] - q['fraction']))[:NBR]
        choices = (small, by_time, [small[i] for i in n1], [dense[i] for i in n2])
        output.append(dict(episode=q['episode'], task=q['task'], frame=q['frame'],
                           distance=dict(sparse=float(d1[n1[0]]), broad=float(d2[n2[0]])),
                           scores={mode: measure(x, q) for mode, x in zip(MODES, choices, strict=True)}))
    matched = {r['episode']: r for r in read(DINO_DIR/'verified.json')['clean']}
    support = []
    for q in dino_clean:
        small, _ = banks[q['task']]
        active, distances = nearest(q['state'], small, scales[q['task']])
        old = matched[q['episode']]
        assert old['frame'] == q['frame'] and old['task'] == q['task']
        counts = np.array(old['matches_per_reference'][0])
        assert counts.shape == (6,) and counts.sum() == 392
        support.append(dict(episode=q['episode'], task=q['task'], outside_near_3=int(392-counts[active].sum()),
                            dino_weighted_distance=float(np.average(distances, weights=counts)),
                            uniform_distance=float(distances.mean()), closest=float(distances[active[0]])))
    stats = {mode: {m: float(np.mean([r['scores'][mode][m] for r in output])) for m in ('xyz', 'gripper')} for mode in MODES}
    diagnostics = dict(archived_clean_windows=len(support), patches_per_window=392,
                       median_patch_fraction_outside_near_3=float(np.median([r['outside_near_3']/392 for r in support])),
                       median_nearest_distance={name: float(np.median([r['distance'][name] for r in output])) for name in ('sparse','broad')})
    write(ROOT/'completed.json', dict(plan_sha256=sha(PLAN), results=stats, diagnostics=diagnostics,
          validation_cases=output, clean_dino_support=support, scale={t: v.tolist() for t, v in scales.items()},
          plus_inputs=0, model_updates=0, scored_rollouts=0))
    print(stats, diagnostics, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().operation]()
