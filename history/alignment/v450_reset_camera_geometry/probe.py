"""Check simple geometric and color conventions on clean first observations."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]
PLAN = ROOT / 'plan.json'
SOURCE = ROOT.parent / 'v442_clean_familiarity_transfer/plan.json'
SPLIT = WORK / 'dataset_split_v3.json'
VIEWS = ('image', 'wrist_image')
SHIFTS = (-8, -4, 0, 4, 8)
FLIPS = ('identity', 'hflip', 'vflip', 'both', 'other_camera')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('x') as fd:
        json.dump(data, fd, indent=2, allow_nan=False)
        fd.write('\n')


def gradient(raw):
    f = raw.astype(np.float64) @ np.array([.299, .587, .114]) / 255.
    dy, dx = np.gradient(f)
    return np.stack((dx, dy), axis=-1)


def inner(a, b):
    x, y = a.ravel(), b.ravel()
    length = np.sqrt(np.square(x).sum() * np.square(y).sum())
    return float((x*y).sum()/length) if length > 1e-12 else 0.


def profile(images):
    values = np.stack(images).astype(np.float64)
    assert values.shape == (6, 256, 256, 3)
    median = np.median(values, axis=0)
    dispersion = np.std(values, axis=0).mean(axis=-1)
    grad = gradient(median)
    mag = np.linalg.norm(grad, axis=-1)
    interior = np.zeros(mag.shape, dtype=bool)
    interior[10:-10, 10:-10] = True
    stable = (dispersion <= np.median(dispersion[interior])) & interior
    edges = stable & (mag >= np.median(mag[stable]))
    assert edges.sum() > 1000
    return median, grad, edges


def metrics(image, other, descriptors):
    median, g, mask = descriptors
    x = gradient(image)
    target = g[mask]
    variants = (image, image[:, ::-1], image[::-1], image[::-1, ::-1], other)
    scores = {name: inner(gradient(v)[mask], target) for name, v in zip(FLIPS, variants, strict=True)}
    shifts = {(dy, dx): inner(np.roll(x, (dy, dx), axis=(0,1))[mask], target) for dy, dx in product(SHIFTS, repeat=2)}
    best = max(shifts, key=shifts.get)
    return dict(orientation=scores, best_shift=list(best), best_shift_score=shifts[best], stable_edges=int(mask.sum()),
                rgb_mae=float(np.abs(image.astype(float)[mask]-median[mask]).mean()/255.),
                bgr_mae=float(np.abs(image[..., ::-1].astype(float)[mask]-median[mask]).mean()/255.))


def path_for(repo, episode, view):
    return WORK / 'phase1/assets' / repo / f'videos/chunk-000/observation.images.{view}/episode_{episode:06d}.mp4'


def freeze():
    rng = np.random.default_rng(450)
    test = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    desc = profile([test]*6)
    shifted = np.roll(test, (4, -8), axis=(0,1))
    assert metrics(shifted, test, desc)['best_shift'] == [-4, 8]
    assert metrics(test[:, ::-1], test, desc)['orientation']['hflip'] > .999
    prior = read(SOURCE)
    train = prior['train']
    held = list({r['episode']: r for r in prior['cold_clean']}.values())
    simulator = [r for r in prior['starts'] if r['category'] == 'Clean']
    assert len(train) == 60 and len(held) == 51 and len(simulator) == 20
    assert not {r['episode'] for r in train} & {r['episode'] for r in held}
    repo = read(SPLIT)['repo_id']
    paths = {str(path_for(repo, r['episode'], v)) for r in train+held for v in VIEWS}
    paths |= {r['observation'] for r in simulator}
    hashes = {p: prior['sources'][p] for p in sorted(paths)}
    hashes.update({str(f): sha(f) for f in (Path(__file__), SOURCE, SPLIT)})
    write(PLAN, dict(sources=hashes, train=train, held=held, simulator=simulator, repo=repo, shifts=SHIFTS, flips=FLIPS,
        operation='First stored demonstration frames and matched clean simulation starts. Static edge map of six demonstrations per task and camera.',
        metrics='Gradient direction cosine, axis orientation, swapped camera, channel-order MAE, and fixed ±8-pixel grid of shifts.',
        plus_inputs=0, changed_preprocessing=False, new_optimizer_updates=0, new_scored_rollouts=0))


def frames(repo, e):
    import av

    result = []
    for view in VIEWS:
        with av.open(str(path_for(repo, e, view))) as video:
            frame = next(video.decode(video=0)).to_ndarray(format='rgb24')
        assert frame.shape == (256, 256, 3) and frame.dtype == np.uint8
        result.append(frame)
    return tuple(result)


def report(rows):
    mid = lambda x: float(np.median(x))
    data = {}
    for view in VIEWS:
        d = [r['views'][view] for r in rows]
        raw = [r['orientation']['identity'] for r in d]
        improvements = [r['best_shift_score']-o for r,o in zip(d, raw, strict=True)]
        data[view] = dict(identity=mid(raw), orientation={a: mid([r['orientation'][a] for r in d]) for a in FLIPS},
            shifted=mid([r['best_shift_score'] for r in d]), median_shift_gain=mid(improvements),
            shifts_above_002=sum(v > .02 for v in improvements),
            any_flip_wins_above_002=sum(max(r['orientation'][m] for m in FLIPS[1:])-o > .02 for r, o in zip(d, raw, strict=True)),
            rgb_mae=mid([r['rgb_mae'] for r in d]), bgr_mae=mid([r['bgr_mae'] for r in d]))
    return data


def run():
    p = read(PLAN)
    assert all(sha(Path(path)) == h for path,h in p['sources'].items())
    banks = {}
    for t in range(10):
        samples = [frames(p['repo'], r['episode']) for r in p['train'] if r['task'] == t]
        banks[t] = [profile([item[view] for item in samples]) for view in range(2)]
    rows = dict(original_held=[], simulator_clean=[])
    for key, cohort in (('original_held', p['held']), ('simulator_clean', p['simulator'])):
        for r in cohort:
            if key == 'original_held':
                pair = frames(p['repo'], r['episode'])
            else:
                with np.load(r['observation'], allow_pickle=False) as packet:
                    pair = tuple(packet[v] for v in VIEWS)
            assert all(x.shape == (256, 256, 3) and x.dtype == np.uint8 for x in pair)
            views = {v: metrics(pair[i], pair[1-i], banks[r['task']][i]) for i,v in enumerate(VIEWS)}
            rows[key].append(dict(id=r.get('case', r.get('episode')), task=r['task'], views=views))
    summaries = {k: report(value) for k,value in rows.items()}
    write(ROOT/'completed.json', dict(plan_sha256=sha(PLAN), rows=rows, summaries=summaries,
                                    model_updates=0, added_rollouts=0, only_clean_images=True))
    for key, stat in summaries.items():
        print(key, stat, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().stage]()
