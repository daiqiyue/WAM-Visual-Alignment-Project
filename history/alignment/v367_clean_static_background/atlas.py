"""Estimate immobile external-camera support from original clean demonstrations."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import av
import cv2
import numpy as np


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
SPLIT = ROOT / 'dataset_split_v3.json'
MASK_PROOF = ROOT / 'alignment/v201_clean_foreground_support/verified.json'
PLAN = BASE / 'plan.json'
RANGE_LIMIT = 6
OUTSIDE_ENVELOPE = 16
BORDER = 5
FRAME_FRACTIONS = tuple(i / 8 for i in range(9))


def read(path):
    return json.loads(Path(path).read_text())


def hash_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, contents):
    with path.open('x') as stream:
        json.dump(contents, stream, indent=2)
        stream.write('\n')


def episode_split(split):
    data = read(SPLIT)
    rows = [r for r in data['episodes'] if r['split'] == split and r['length'] >= 9]
    assert len(rows) == {'train': 308, 'validation': 71}[split]
    return ROOT / 'phase1/assets' / data['repo_id'], rows


def pristine_frames(base, row):
    indices = {int((row['length'] - 1) * fraction) for fraction in FRAME_FRACTIONS}
    assert len(indices) == 9
    path = base / f"videos/chunk-000/observation.images.image/episode_{row['episode_index']:06d}.mp4"
    emitted = 0
    with av.open(str(path)) as container:
        for i, packet in enumerate(container.decode(video=0)):
            if i in indices:
                emitted += 1
                yield i, packet.to_ndarray(format='rgb24')
    assert emitted == len(indices) and i + 1 == row['length']


def support(low, high, task_cells):
    assert low.shape == high.shape and low.shape[2] == 3 and task_cells.shape == (14, 14)
    stable = (high.astype(np.int16) - low <= RANGE_LIMIT).all(axis=2)
    protected = cv2.resize(task_cells.astype(np.uint8), (stable.shape[1], stable.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
    safe = stable & ~protected
    kernel = np.ones((2 * BORDER + 1, 2 * BORDER + 1), dtype=np.uint8)
    return cv2.erode(safe.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def project(image, low, high, eligible):
    assert image.shape == low.shape == high.shape and image.dtype == np.uint8
    pixels = image.astype(np.int16)
    deviant = ((pixels < low.astype(np.int16) - OUTSIDE_ENVELOPE) |
               (pixels > high.astype(np.int16) + OUTSIDE_ENVELOPE)).any(axis=2)
    used = deviant & eligible
    if not used.any():
        return image, used
    center = (low.astype(np.uint16) + high + 1) // 2
    output = image.copy()
    output[used] = center[used]
    return output, used


def fixture():
    original = np.full((56, 56, 3), 70, dtype=np.uint8)
    low, high = original.copy(), original.copy()
    high[28:31, 28:31] = 93
    cells = np.zeros((14, 14), dtype=bool)
    cells[5, 5] = True
    eligible = support(low, high, cells)
    assert eligible[8, 8] and not eligible[20:24, 20:24].any() and not eligible[28:31, 28:31].any()
    current = original.copy()
    current[8, 8] = (55, 54, 62)
    current[40, 41] = (55, 53, 62)
    current[21, 22] = 150
    result, changed = project(current, low, high, eligible)
    assert changed.sum() == 1 and changed[40, 41]
    assert np.array_equal(result[40, 41], original[40, 41]) and np.array_equal(result[~changed], current[~changed])
    assert project(original, low, high, eligible)[0] is original


def stamp():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    fixture()
    proof = read(MASK_PROOF)
    assert proof['original_clean_only'] and not proof['policy_updates'] and not proof['new_policy_rollouts']
    sources = {str(p): hash_file(p) for p in (Path(__file__), BASE / 'CPU.sbatch', SPLIT, MASK_PROOF)}
    for path, checksum in proof['sources'].items():
        assert hash_file(path) == checksum
        data = read(path)
        coverage = data['coverage']
        assert hash_file(coverage) == data['coverage_sha256']
        sources[path], sources[coverage] = checksum, data['coverage_sha256']
    write_new(PLAN, dict(utc=stamp(), sources=sources, training_split='original clean train only',
                         fitting_frames=list(FRAME_FRACTIONS), range_limit=RANGE_LIMIT,
                         outside_envelope=OUTSIDE_ENVELOPE, border_pixels=BORDER,
                         camera='external', runtime_inputs=['current external RGB', 'instruction'],
                         rollout_status='not run', study='preliminary static support and held clean changes'))


def masks():
    combined = np.zeros((10, 14, 14), dtype=bool)
    held = {}
    _, train = episode_split('train')
    _, val = episode_split('validation')
    train_ids, val_ids = ({r['episode_index']: r['task_index'] for r in rs} for rs in (train, val))
    assert train_ids.keys().isdisjoint(val_ids)
    registered = set()
    for path in read(MASK_PROOF)['sources']:
        pack = read(path)
        with np.load(pack['coverage'], allow_pickle=False) as record:
            for row, mask in zip(pack['rows'], record['coverage'], strict=True):
                if row['camera'] != 'image':
                    continue
                ep, task = row['episode'], pack['task']
                valid = mask.reshape(14, 14) > 0
                if row['split'] == 'train':
                    assert train_ids[ep] == task
                    combined[task] |= valid
                    registered.add(ep)
                else:
                    assert row['split'] == 'validation' and val_ids[ep] == task
                    held.setdefault((ep, row['frame']), np.zeros((14, 14), dtype=bool))
                    held[ep, row['frame']] |= valid
    assert combined.any(axis=(1, 2)).all()
    return combined, held, len(registered)


def run():
    cv2.setNumThreads(1)
    fixture()
    plan = read(PLAN)
    assert all(hash_file(path) == check for path, check in plan['sources'].items())
    objects, held_support, mask_episodes = masks()
    base, train = episode_split('train')
    extrema = {}
    by_task = defaultdict(list)
    instructions = {}
    for i, row in enumerate(train):
        task = row['task_index']
        previous = instructions.setdefault(task, row['instruction'])
        assert previous == row['instruction']
        for _, rgb in pristine_frames(base, row):
            low, high = extrema.setdefault(task, (np.full_like(rgb, 255), np.zeros_like(rgb)))
            np.minimum(low, rgb, out=low)
            np.maximum(high, rgb, out=high)
        by_task[task].append(row['episode_index'])
        if (i + 1) % 50 == 0:
            print('ORIGINAL_TRAIN_EPISODES', i + 1, flush=True)
    assert sorted(extrema) == list(range(10)) and len(set(instructions.values())) == 10
    allowed = {task: support(*extrema[task], objects[task]) for task in extrema}
    base, valid = episode_split('validation')
    observations = []
    for row in valid:
        ep, task = row['episode_index'], row['task_index']
        assert instructions[task] == row['instruction']
        for frame, rgb in pristine_frames(base, row):
            _, selected = project(rgb, *extrema[task], allowed[task])
            held = held_support.get((ep, frame))
            # This overlap is descriptive. Held contours do not affect the fitted model.
            collision = None if held is None else int(np.count_nonzero(selected & cv2.resize(
                held.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)))
            observations.append(dict(episode=ep, task=task, frame=frame, selected=int(selected.sum()),
                                     pixels=selected.size, held_grid_overlap=collision))
    # Separately audit the fitted mask against each available held-out contour grid.
    val_index = {r['episode_index']: r['task_index'] for r in valid}
    contour_overlap = []
    for (ep, _), grid in held_support.items():
        task = val_index[ep]
        shape = allowed[task].shape
        protected = cv2.resize(grid.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        contour_overlap.append(int(np.count_nonzero(allowed[task] & protected)))
    target = BASE / 'clean_external_atlas.npz'
    with target.open('xb') as stream:
        np.savez_compressed(stream, instructions=np.array([instructions[t] for t in range(10)]),
                            low=np.stack([extrema[t][0] for t in range(10)]),
                            high=np.stack([extrema[t][1] for t in range(10)]),
                            allowed=np.stack([allowed[t] for t in range(10)]))
    write_new(BASE / 'verified.json', dict(utc=stamp(), plan_sha256=hash_file(PLAN), artifact_sha256=hash_file(target),
              source_train_episodes=len(train), source_training_frames=len(train)*len(FRAME_FRACTIONS),
              mask_training_episodes=mask_episodes, validation_episodes=len(valid), held_decoded_frames=len(observations),
              task_support={t: dict(episodes=len(by_task[t]), ratio=float(allowed[t].mean()),
                                    task_cells_protected=int(objects[t].sum())) for t in range(10)},
              held_registration_frames=len(contour_overlap), held_registration_any_overlap=sum(x > 0 for x in contour_overlap),
              modified_clean_validation_frames=sum(r['selected'] > 0 for r in observations),
              plus_inputs=0, optimizer_updates=0, new_rollouts=0, observations=observations))
    print('ORIGINAL_CLEAN_TRAIN_VALIDATION', len(train), len(valid), len(observations), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run', 'fixture'))
    {'freeze': freeze, 'run': run, 'fixture': fixture}[parser.parse_args().stage]()
