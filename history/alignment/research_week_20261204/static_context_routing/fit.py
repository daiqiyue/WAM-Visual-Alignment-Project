"""Fit a clean-only appearance reference on DINO-stable exterior patches."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.clean_appearance_router.appearance import block_distances


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
SPLIT = ALIGN.parent / 'dataset_split_v3.json'
RAW = ALIGN / 'v320_contact_lead_visual_probe/plan.json'
ENCODER = ALIGN / 'assets/facebook/dinov2-with-registers-base'
PLAN = HERE / 'execution.json'
METHODS = ('static', 'uniform')
SIDE = 14
KEEP = 16


def patches():
    grid = np.arange(SIDE**2).reshape(SIDE, SIDE)
    return [grid[y:y+7, x:x+7] for y in (0, 7) for x in (0, 7)]


def mask(grid, method):
    if method == 'uniform':
        return np.concatenate([part[::2, ::2].ravel() for part in patches()])
    center = np.median(grid, axis=0)
    variability = np.mean(np.square(grid - center), axis=(0, 3)).ravel()
    selected = []
    for part in patches():
        indices = part.ravel()
        selected.extend(indices[np.argsort(variability[indices], kind='stable')[:KEEP]])
    return np.asarray(selected)


def appearance(image):
    canonical = Image.fromarray(image).resize((128, 128), Image.Resampling.BOX)
    rgb = np.asarray(canonical.resize((112, 112), Image.Resampling.BOX), dtype=np.float32) / 255.
    color = rgb.reshape(14, 8, 14, 8, 3).transpose(0, 2, 1, 3, 4).reshape(196, 64, 3)
    color = np.quantile(color, [.25, .5, .75], axis=1).transpose(1, 0, 2).reshape(196, 9)
    luma = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
    edge = np.pad(luma, 1, mode='edge')
    lap = np.abs(4 * luma - edge[:-2, 1:-1] - edge[2:, 1:-1] - edge[1:-1, :-2] - edge[1:-1, 2:])
    texture = lap.reshape(14, 8, 14, 8).transpose(0, 2, 1, 3).reshape(196, 64)
    texture = np.quantile(texture, [.25, .5, .75, .9], axis=1).T
    return color, texture


def fit_reference(rows, indices):
    scales = (.015, .0075)
    reference = []
    scores = []
    for raw, floor in zip(rows, scales, strict=True):
        values = raw[:, indices, :].reshape(len(raw), -1)
        center = np.median(values, axis=0)
        scale = np.maximum(1.4826 * np.median(np.abs(values-center), axis=0), floor)
        loo = np.array([block_distances(v, np.delete(values,i,axis=0), scale) for i,v in enumerate(values)])
        normalizer = max(float(np.median(loo)), .05)
        reference.append(dict(episodes=values.tolist(), scale=scale.tolist(), normalizer=normalizer))
        scores.append(loo / normalizer)
    return dict(patches=indices.tolist(), blocks=reference), np.max(scores, axis=0)


def pack(raw):
    return dict(patches=np.asarray(raw['patches']),
                blocks=[(np.asarray(v['episodes']), np.asarray(v['scale']), v['normalizer']) for v in raw['blocks']])


def score(values, weights):
    return max(block_distances(v[weights['patches']].ravel(), ref, scale) / normalizer
               for v,(ref,scale,normalizer) in zip(values, weights['blocks'], strict=True))


def freeze():
    inventory = read(RAW)['tasks']
    split = {r['episode_index']: (r['task_index'], r['split']) for r in read(SPLIT)['episodes']}
    records = {}
    for token, task in inventory.items():
        assert 'libero_10' in task['url'].lower() and 'libero-plus' not in task['url'].lower()
        for row in task['samples']:
            e = row['episode']
            assert split[e] == (int(token), row['split']) and e not in records
            records[e] = dict(task=int(token), split=row['split'], raw_demo=row['raw_demo'])
    counts = Counter(r['split'] for r in records.values())
    assert counts == {'train': 308, 'validation': 70}
    sources = [RAW, SPLIT, Path(__file__), HERE / 'protocol.md', HERE / 'FIT.sbatch',
               ENCODER / 'config.json', ENCODER / 'model.safetensors',
               WEEK / 'grasp_offset_transfer/visual_fit.py', ALIGN / 'v315_raw_camera_probe_recovery/extract.py',
               WEEK / 'clean_appearance_router/appearance.py', ALIGN / 'v150_clean_demo_physics/range_h5.py']
    write(PLAN, dict(sources={str(p): sha(p) for p in sources}, methods=list(METHODS), clean_counts=counts,
                     stable_patches_per_quadrant=KEEP, threshold_quantile=.99, plus_training_inputs=0,
                     records={str(e): r for e,r in sorted(records.items())}))
    print('Frozen split', counts, flush=True)


def arrays(phase, plan, vision=None):
    import h5py
    from research_week_20261204.grasp_offset_transfer.visual_fit import sha_frame
    from research_week_20261204.scene_visual.validate import RangeFile

    sources = read(RAW)['tasks']
    all_features, frames, byte_counts = {}, {}, {}
    for task in range(10):
        data = sources[str(task)]
        events = [(int(e),row) for e,row in plan['records'].items() if row['task'] == task and row['split'] == phase]
        original_records = {r['episode']: r for r in data['samples']}
        values = []
        with RangeFile(data['url'], byte_limit=256 * 1024**2) as stream, h5py.File(stream,'r') as database:
            for e,row in events:
                assert row['raw_demo'] == original_records[e]['raw_demo'] and original_records[e]['split'] == phase
                obs = database['data'][row['raw_demo']]['obs']
                image = np.ascontiguousarray(obs['agentview_rgb'][0][::-1, ::-1])
                numeric = appearance(image)
                # The teacher interface accepts a pair; the exterior image is its only source here.
                grid = vision.grid((image, image))[0] if vision is not None else None
                frames[str(e)] = sha_frame(image, np.r_[obs['ee_states'][0], obs['gripper_states'][0]])
                values.append((e, numeric, grid))
            byte_counts[str(task)] = stream.downloaded
        all_features[task] = values
        print(phase, 'task', task, 'episodes', len(values), flush=True)
    assert len(frames) == plan['clean_counts'][phase]
    return all_features, frames, byte_counts


def fit():
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, setup

    plan = read(PLAN)
    assert plan['plus_training_inputs'] == 0 and all(sha(Path(p)) == h for p,h in plan['sources'].items())
    allocation = setup()
    output = HERE / f"GPU_{allocation['JobId']}"
    output.mkdir()
    raw, train_hashes, traffic = arrays('train', plan, Vision())
    models, train_scores = {k: {} for k in METHODS}, {k: [] for k in METHODS}
    for task, events in raw.items():
        grid = np.stack([e[2] for e in events])
        values = tuple(np.stack([e[1][i] for e in events]) for i in range(2))
        for method in METHODS:
            weights, measured = fit_reference(values, mask(grid, method))
            models[method][str(task)] = weights
            train_scores[method].extend(measured)
    thresholds = {m: float(np.quantile(v, plan['threshold_quantile'], method='higher')) for m,v in train_scores.items()}
    model = output / 'weights.json'
    write(model, dict(lock=sha(PLAN), models=models, thresholds=thresholds, plus_training_inputs=0,
                      clean_train=308))
    val, val_hashes, val_traffic = arrays('validation', plan)
    assert train_hashes.keys().isdisjoint(val_hashes)
    records = []
    for task, rows in val.items():
        weights = {m: pack(models[m][str(task)]) for m in METHODS}
        for e,values,_ in rows:
            records.append(dict(episode=e, task=task, scores={m: score(values, weights[m]) for m in METHODS}))
    flagged = {m: sum(r['scores'][m] > thresholds[m] for r in records) for m in METHODS}
    hashes = output / 'frame_hashes.json'
    write(hashes, dict(train=train_hashes, validation=val_hashes))
    write(output / 'verified.json', dict(lock=sha(PLAN), episodes=plan['clean_counts'], thresholds=thresholds,
                weights=sha(model), frame_hashes=sha(hashes), validation=records, flagged=flagged,
                encoder_and_actor_updates=0, plus_training_inputs=0, public_training_bytes=traffic,
                public_validation_bytes=val_traffic))
    print('Clean validation flags', flagged, 'thresholds', thresholds, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze','fit'))
    {'freeze': freeze, 'fit': fit}[cli.parse_args().mode]()
