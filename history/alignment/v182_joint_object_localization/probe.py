"""Find both visible task objects without giving the readout either true position."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v128_clean_motion_prior.retrieval import pose
from v166_clean_object_motion_readout.probe import read, slurm_done
from v176_cross_view_object_correspondence.data import PLAN as LABELS
from v178_dense_cross_view_retrieval.probe import GRID


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
METHODS = ('pose_task', 'pose_task_and_visual', 'misregistered_visual_control')
VIEWS = ('external', 'wrist')
PROJECTION_SEED = 18201
FEATURE_WIDTH = 64


def label_density(rows):
    centers = (np.asarray([r['centers'] for r in rows]) + .5) / 256.
    xy = centers.swapaxes(1, 2)
    distance = np.square(xy[:, :, :, None] - GRID).sum(axis=-1)
    return np.exp(-distance / (2 * (.65 / 14) ** 2)).sum(axis=2)


def ridge(x, y, w, penalty):
    # Keep the intercept unpenalized and use an absolute scale floor.
    w = w / w.sum()
    mean = w @ x
    centered = x - mean
    scale = np.maximum(np.sqrt(w @ np.square(centered)), .04)
    normalized = centered / scale
    average = w @ y
    strength = normalized.T @ (w[:, None] * normalized)
    coefficient = np.linalg.solve(strength + penalty * np.eye(x.shape[1]), normalized.T @ (w[:, None] * (y - average)))
    return mean, scale, average, coefficient


def predict(x, fit):
    mean, scale, average, coefficient = fit
    return average + ((x - mean) / scale) @ coefficient


def weight_by_episode(episode):
    counts = Counter(episode.tolist())
    return np.asarray([1 / counts[i] for i in episode])


def visual_design(features):
    centered = GRID - .5
    return np.concatenate([features, features * centered[:, 0, None], features * centered[:, 1, None]], axis=-1)


def score_maps(train_pose, train_features, train_task, train_episode, targets, val_pose, val_features, val_task):
    shape = (len(val_task), len(VIEWS), len(GRID))
    base, residual = np.full(shape, np.nan), np.full(shape, np.nan)
    for task in sorted(set(val_task)):
        ti, vi = train_task == task, val_task == task
        states, episodes, labels = train_pose[ti], train_episode[ti], targets[ti]
        weights = weight_by_episode(episodes)
        fold = np.searchsorted(np.unique(episodes), episodes) % 5
        assert len(set(fold)) == 5
        for camera in range(len(VIEWS)):
            y = labels[:, camera]
            prior = ridge(states, y, weights, .1)
            base[vi, camera] = predict(val_pose[vi], prior)
            oof = np.empty_like(y)
            for f in range(5):
                selected = fold == f
                oof[selected] = predict(states[selected], ridge(states[~selected], y[~selected], weights[~selected], .1))
            x = visual_design(train_features[ti, camera]).reshape(len(states) * len(GRID), -1)
            correction = ridge(x, (y - oof).reshape(-1, 1), np.repeat(weights, len(GRID)), .25)
            query = visual_design(val_features[vi, camera]).reshape(sum(vi) * len(GRID), -1)
            residual[vi, camera] = predict(query, correction).reshape(sum(vi), len(GRID))
    shifted = np.roll(residual.reshape(len(val_task), 2, 14, 14), (5, 7), axis=(2, 3)).reshape(shape)
    result = dict(zip(METHODS, (base, base + residual, base + shifted), strict=True))
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def checks():
    xy = GRID[[14, 171, 40, 196 - 1]].reshape(2, 2, 2)
    rows = [{'centers': (xy * 256 - .5).tolist()}]
    y = label_density(rows)
    assert y.shape == (1, 2, 196) and set(np.argsort(y[0, 0])[-2:]) == {14, 40}
    assert set(np.argsort(y[0, 1])[-2:]) == {171, 195}
    rng = np.random.default_rng(182)
    x = rng.normal(size=(15, 2))
    z = np.ones((15, 2, 196, 2))
    score = score_maps(x, z, np.zeros(15), np.arange(15), np.repeat(y, 15, axis=0), x[:2], z[:2], np.zeros(2))
    assert all(np.allclose(v, y) for v in score.values())
    assert np.allclose(weight_by_episode(np.asarray([10, 10, 11])), [.5, .5, 1.])
    return True


def freeze():
    from v124_future_noise_medoid.screen import PLAN as CHECKPOINT, checked as checkpoint_plan

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES') and checks()
    p = read(LABELS)
    source = LABELS.parent / 'verified.json'
    proof = read(source)
    slurm_done(str(proof['job']))
    assert p['original_clean_only'] and all(sha(f) == h for f, h in p['sources'].items())
    split = ROOT / 'dataset_split_v3.json'
    episodes = {r['episode_index']: r for r in read(split)['episodes']}
    coverage = {}
    for partition, rows in p['rows'].items():
        windows = [r['window'] for r in rows]
        assert len(windows) == len({(r['episode_index'], r['frame']) for r in windows})
        assert all(episodes[w['episode_index']]['split'] == w['split'] == partition for w in windows)
        assert all(episodes[w['episode_index']]['task_index'] == w['task_index'] for w in windows)
        assert np.asarray([r['centers'] for r in rows]).shape == (len(windows), 2, 2, 2)
        coverage[partition] = dict(windows=len(rows), episodes=len({w['episode_index'] for w in windows}),
                                   tasks=sorted({w['task_index'] for w in windows}))
    files = (LABELS, source, CHECKPOINT, split, Path(__file__), BASE / 'audit.py', BASE / 'PROBE_GPU.sbatch')
    lock = dict(utc=now(), labels=str(LABELS), checkpoint_sha256=checkpoint_plan()['checkpoint_sha256'],
                original_clean_only=True, sources={str(f): sha(f) for f in files}, coverage=coverage,
                input='current original two RGB views, original proprio and task; both true positions excluded',
                primary='episode-weighted symmetric two-object mean pixel error; each camera and pooled; six locked tasks',
                projection_seed=PROJECTION_SEED, validation_fitting=False, tests=checks())
    lock['identity_sha256'] = digest(lock)
    write(PLAN, lock)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert plan['original_clean_only'] and all(sha(f) == h for f, h in plan['sources'].items())
    return plan


def extract(runtime, data, windows, projection):
    import torch
    from torch.nn.functional import layer_norm
    from v157_clean_carried_regions.probe import assert_reader

    features = np.empty((len(windows), 2, 196, FEATURE_WIDTH), dtype=np.float32)
    states = []
    with torch.no_grad():
        for i, window in enumerate(windows):
            item = data.at(window)
            observation = item['current']
            seed = 176000 + 10000 * window['episode_index'] + window['frame']
            hidden, meta = runtime.action_conditioning_pass(observation, seed)
            assert not meta['GT_future_in_condition'] and meta['camera_order'] == list(VIEWS)
            memory = runtime.memories(hidden, observation)[0]
            assert memory.shape == (1, 784, 2048)
            if i == 0:
                assert_reader(runtime, item, seed, memory)
            grid = memory.reshape(2, 14, 2, 14, 2048)[0].permute(1, 0, 2, 3).reshape(2, 196, 2048).float()
            reduced = layer_norm(grid, (2048,)) @ projection
            reduced = reduced - reduced.mean(dim=1, keepdim=True)
            features[i] = torch.nn.functional.normalize(reduced, dim=-1).cpu().numpy()
            states.append(pose(observation.proprio[None])[0])
            if (i + 1) % 100 == 0:
                print(f'{window["split"]} features {i + 1}/{len(windows)}', flush=True)
    return np.stack(states), features


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked as checkpoint_plan, restore

    dev = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper() and checks()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    point = checkpoint_plan()
    assert point['checkpoint_sha256'] == plan['checkpoint_sha256']
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    runtime = restore(out / 'runtime', point)
    runtime.model.eval().requires_grad_(False)
    before = fingerprint(runtime.model)
    z = torch.randn((2048, FEATURE_WIDTH), generator=torch.Generator().manual_seed(PROJECTION_SEED)).cuda() / FEATURE_WIDTH ** .5
    rows = read(plan['labels'])['rows']
    train = [r['window'] for r in rows['train']]
    validation = [r['window'] for r in rows['validation']]
    x, f = extract(runtime, Windows('train'), train, z)
    q, g = extract(runtime, Windows('validation'), validation, z)
    tasks = lambda windows: np.asarray([w['task_index'] for w in windows])
    scores = score_maps(x, f, tasks(train), np.asarray([w['episode_index'] for w in train]),
                        label_density(rows['train']), q, g, tasks(validation))
    assert runtime.teacher is None and fingerprint(runtime.model) == before
    predictions = out / 'predictions.npz'
    np.savez_compressed(predictions, **scores)
    write(out / 'completed.json', dict(utc=now(), job=job, node=dev['NodeList'], plan=plan['identity_sha256'],
          train_windows_sha256=digest(train), validation_windows_sha256=digest(validation), frozen_fingerprint=before,
          original_clean_only=True, actual_first_reader_verified=True, validation_target_inputs=0, policy_updates=0,
          new_rollouts=0, predictions_sha256=sha(predictions)))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--freeze', action='store_true')
    args = cli.parse_args()
    freeze() if args.freeze else run()
