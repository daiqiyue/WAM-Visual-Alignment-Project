"""Test wider background support with clean-only trimmed per-pixel color ranges."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np

from v367_clean_static_background import atlas


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
STRICT = atlas.BASE / 'clean_external_atlas.npz'
TAILS = (0.02, 0.05)


def freeze():
    proof = atlas.read(atlas.BASE / 'verified.json')
    assert proof['source_train_episodes'] == 308 and proof['plus_inputs'] == 0
    assert atlas.hash_file(STRICT) == proof['artifact_sha256']
    src = atlas.read(atlas.PLAN)['sources']
    assert all(atlas.hash_file(f) == h for f, h in src.items())
    src.update({str(p): atlas.hash_file(p) for p in (Path(__file__), BASE / 'CPU.sbatch', STRICT,
                atlas.PLAN, atlas.BASE / 'verified.json')})
    atlas.write_new(PLAN, dict(utc=atlas.stamp(), fit='Original clean train camera RGB, unchanged v367 object protection',
        tails=TAILS, tolerances='same range, dilation and deployment RGB threshold as v367',
        validation=['all nine evenly spaced original clean frames from each isolated demo',
                    'all independent original clean registered task-object frames'],
        selection='largest training support where macro support expands by at least 25%, '
                  'held frame mean changed-pixel fraction <= 0.0005, and no edited held contour pixel',
        source_sha256=src, no_plus_inputs=True))


def extrema(values, tail):
    trim = int(len(values) * tail)
    upper = len(values) - 1 - trim
    prepared = np.partition(values, (trim, upper), axis=0)
    return prepared[trim].copy(), prepared[upper].copy()


def targeted_frames(root, row, indices):
    path = root / f"videos/chunk-000/observation.images.image/episode_{row['episode_index']:06d}.mp4"
    count = 0
    with av.open(str(path)) as container:
        for frame, packet in enumerate(container.decode(video=0)):
            if frame in indices:
                count += 1
                yield frame, packet.to_ndarray(format='rgb24')
    assert count == len(indices) and frame + 1 == row['length']


def run():
    cv2.setNumThreads(1)
    config = atlas.read(PLAN)
    assert config['no_plus_inputs'] and config['tails'] == list(TAILS)
    assert all(atlas.hash_file(f) == h for f, h in config['source_sha256'].items())
    task_masks, held, mask_episodes = atlas.masks()
    train_root, train = atlas.episode_split('train')
    val_root, validation = atlas.episode_split('validation')
    with np.load(STRICT, allow_pickle=False) as bank:
        strict = list(zip(bank['low'], bank['high'], bank['allowed'], strict=True))
        instructions = bank['instructions']
    val_grids = defaultdict(dict)
    for (episode, frame), grid in held.items():
        val_grids[episode][frame] = grid
    fitted = {'strict': strict, **{str(tail): [] for tail in TAILS}}
    rows = []
    for task in range(10):
        training = [r for r in train if r['task_index'] == task]
        values = np.stack([pixels for r in training for _, pixels in atlas.pristine_frames(train_root, r)])
        low, high, _ = strict[task]
        assert np.array_equal(values.min(0), low) and np.array_equal(values.max(0), high)
        for tail in TAILS:
            a, b = extrema(values, tail)
            fitted[str(tail)].append((a, b, atlas.support(a, b, task_masks[task])))
        del values
        for row in (r for r in validation if r['task_index'] == task):
            ep = row['episode_index']
            fixed = {int((row['length'] - 1) * f) for f in atlas.FRAME_FRACTIONS}
            grids = val_grids[ep]
            for frame, image in targeted_frames(val_root, row, fixed | grids.keys()):
                contour = grids.get(frame)
                if contour is not None:
                    contour = cv2.resize(contour.astype(np.uint8), image.shape[1::-1],
                                         interpolation=cv2.INTER_NEAREST).astype(bool)
                pixels = {}
                for name, template in fitted.items():
                    _, changed = atlas.project(image, *template[task])
                    pixels[name] = dict(edited=int(changed.sum()),
                                       contour=int((changed & contour).sum()) if contour is not None else None)
                rows.append(dict(episode=ep, frame=frame, task=task, fixed_interval=frame in fixed,
                                 contour_available=contour is not None, pixels=image.shape[0]*image.shape[1], versions=pixels))
        print('REAL_CLEAN_ROBUST_BACKGROUND_TASK', task, len(training), flush=True)
    assert sum(r['fixed_interval'] for r in rows) == 639 and sum(r['contour_available'] for r in rows) == 817
    stats = {}
    regular = [r for r in rows if r['fixed_interval']]
    for name, values in fitted.items():
        coverage = [float(x[2].mean()) for x in values]
        stats[name] = dict(task_coverage=coverage, macro_coverage=float(np.mean(coverage)),
            mean_clean_pixel_change=float(np.mean([r['versions'][name]['edited'] / r['pixels'] for r in regular])),
            interval_changed_frames=sum(r['versions'][name]['edited'] > 0 for r in regular),
            contour_changed_frames=sum((r['versions'][name]['contour'] or 0) > 0 for r in rows),
            changed_contour_pixels=sum(r['versions'][name]['contour'] or 0 for r in rows))
    initial = stats['strict']
    eligible = [n for n, v in stats.items() if n != 'strict' and v['macro_coverage'] >= 1.25 * initial['macro_coverage']
                and v['mean_clean_pixel_change'] <= .0005 and v['changed_contour_pixels'] == 0]
    winner = max(eligible, key=lambda n: stats[n]['macro_coverage']) if eligible else None
    artifact = None
    if winner:
        path = BASE / 'clean_external_atlas.npz'
        a, b, c = [np.stack(items) for items in zip(*fitted[winner], strict=True)]
        with path.open('xb') as file:
            np.savez_compressed(file, low=a, high=b, allowed=c, instructions=instructions)
        artifact = atlas.hash_file(path)
    atlas.write_new(BASE / 'verified.json', dict(utc=atlas.stamp(), plan_sha256=atlas.hash_file(PLAN),
        artifact_sha256=artifact, source_train_episodes=len(train), source_training_frames=len(train)*9,
        validation_episodes=len(validation), held_interval_frames=len(regular), held_registration_frames=817,
        clean_contour_source_train_demos=mask_episodes, chosen=winner, stats=stats, rows=rows,
        plus_inputs=0, optimizer_updates=0, new_rollouts=0))
    print('ROBUST_ATLAS_SCREEN', winner, stats, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().stage]()
