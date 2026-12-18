"""Localize clean tracked regions without assigning negative labels to unknown pixels."""

from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v128_clean_motion_prior.retrieval import read_episode

from .mine import GEOMETRY, camera_in_grip, pixels
from .prepare_probe import BASE, PLAN as PAIRS, read
from .probe import assert_reader, external_current


PLAN = BASE / 'region_plan.json'
MODELS = ('pose_grid', 'pose_grid_h17', 'pose_grid_first_reader')
GRID = np.stack(np.meshgrid(*[(np.arange(14) + .5) * 256 / 14 - .5] * 2), axis=-1).reshape(196, 2)


def target(points):
    distance = np.linalg.norm(GRID[:, None] - np.asarray(points)[None], axis=-1)
    per_point = softmax(-.5 * (distance / 10) ** 2, axis=0)
    return per_point.mean(axis=1)


def fit(design, label, query):
    # Per-observation cell logits compete for the mass of actually tracked points.
    # Unlabeled cells are not assigned a physical background class.
    n = len(label)
    scale = np.maximum(design.reshape(-1, design.shape[-1]).std(axis=0), .02)
    x = design / scale

    def objective(weights):
        logits = x @ weights
        prob = softmax(logits, axis=-1)
        loss = -(label * log_softmax(logits, axis=-1)).sum(axis=1).mean()
        gradient = np.einsum('nb,nbd->d', prob - label, x) / n
        return loss + .10 * np.dot(weights, weights), gradient + .20 * weights

    result = minimize(objective, np.zeros(x.shape[-1]), method='L-BFGS-B', jac=True)
    assert result.success and np.isfinite(result.x).all(), result.message
    return log_softmax((query / scale) @ result.x, axis=-1)


def tests():
    labels = target([GRID[20]])
    assert labels.argmax() == 20 and np.isclose(labels.sum(), 1.)
    design = np.zeros((2, 196, 1))
    design[:, 20, 0] = 1
    prediction = fit(design, np.stack((labels, labels)), design)
    assert (prediction.argmax(axis=1) == 20).all() and np.allclose(np.exp(prediction).sum(axis=1), 1.)
    return dict(normalized_target_on_expected_cell=True, frozen_readout_fits_known_location=True)


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    strict = read(PAIRS)
    assert not strict['eligible']
    proof = read(BASE / 'expanded_verified.json')
    source = BASE / f"EXPAND_{proof['cpu_job']}" / 'completed.json'
    assert sha(source) == proof['completed_sha256']
    reference, cameras = read(source), read(GEOMETRY)
    assert reference['only_original_clean'] and not cameras['used_Plus']
    rows = {}
    for split in ('train', 'validation'):
        dataset = Windows(split)
        episodes = {r['episode_index']: r for r in dataset.episodes}
        rows[split], seen = [], set()
        for r in reference['results'][split]['rows']:
            if not r['points'] or r['episode'] in seen:
                continue
            ep, anchor = r['episode'], r['anchor']
            seen.add(ep)
            spec = episodes[ep]
            state, _ = read_episode(dataset, spec)
            view = cameras['camera_calibration'][spec['instruction']]['geometry']['external']
            pose = camera_in_grip(state[anchor], view)
            grip = pixels(np.zeros((1, 3)), pose, view['fovy'])[0][0]
            rows[split].append(dict(window=dict(episode_index=ep, frame=anchor, task_index=r['task'], split=split),
                                    grip=grip.tolist(), points=[p['anchor_px'] for p in r['points']]))
        assert len(rows[split]) == proof['summary'][split]['coverage']['labelled_episodes']
    assert not {x['window']['episode_index'] for x in rows['train']} & {x['window']['episode_index'] for x in rows['validation']}
    inputs = (Path(__file__), source, PATH_GPU, BASE / 'probe.py', PAIRS, GEOMETRY, ROOT / 'dataset_split_v3.json')
    p = dict(utc=now(), rows=rows, original_clean_only=True, task_skew_reported=True, tests=tests(),
             primary='validation episode mean NLL first-reader vs pose grid; report H17 and all tasks',
             sources={str(path): sha(path) for path in inputs})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print({k: len(v) for k, v in rows.items()}, flush=True)


@torch.no_grad()
def features(rt, rows, split):
    ds = Windows(split)
    z = torch.randn((2048, 24), generator=torch.Generator().manual_seed(15701)).cuda() / 24**.5
    packed = []
    for i, r in enumerate(rows):
        item = ds.at(r['window'])
        w = r['window']
        seed = 157100 + w['episode_index'] * 10000 + w['frame']
        h, info = rt.action_conditioning_pass(item['current'], seed)
        assert not info['GT_future_in_condition'] and info['camera_order'] == ['external', 'wrist']
        reader = rt.memories(h, item['current'])[0]
        if i == 0 and split == 'train':
            assert_reader(rt, item, seed, reader)
        xy = (GRID - 127.5) / 128
        delta = (GRID - np.asarray(r['grip'])) / 128
        radius = np.linalg.norm(delta, axis=1)
        geom = np.column_stack((xy, xy**2, delta, delta**2, radius))
        pose = np.column_stack((geom, (geom[:, :, None] * np.eye(10)[w['task_index']]).reshape(196, -1)))
        visual = [(F.layer_norm(external_current(t), (2048,)).reshape(196, 2048) @ z).cpu().numpy() for t in (h[17], reader)]
        packed.append((pose, *visual))
    return tuple(np.stack(values) for values in zip(*packed, strict=True))


def run():
    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in p['sources'].items()) and p['tests'] == tests()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'REGION_{job}'
    out.mkdir()
    rt = restore(out / 'runtime', native_plan())
    rt.model.eval()
    stable = fingerprint(rt.model)
    train, val = [features(rt, p['rows'][split], split) for split in ('train', 'validation')]
    actual = {key: np.stack([target(r['points']) for r in rows]) for key, rows in p['rows'].items()}
    scores = {}
    for i, mode in enumerate(MODELS):
        a, b = train[0], val[0]
        if i:
            a, b = [np.concatenate((g, z[i]), axis=-1) for g, z in ((a, train), (b, val))]
        predicted = fit(a, actual['train'], b)
        losses = -(actual['validation'] * predicted).sum(axis=1)
        scores[mode] = dict(log_prob=predicted.tolist(), mean_nll=float(losses.mean()), per_episode_nll=losses.tolist())
    assert stable == fingerprint(rt.model) and rt.teacher is None
    write(out / 'completed.json', dict(utc=now(), job=job, plan=p['identity_sha256'], scores=scores, policy_frozen=True,
          validation_episode_count=len(val[0]), training_episode_count=len(train[0]), new_rollouts=0, policy_updates=0))


PATH_GPU = BASE / 'REGION_GPU.sbatch'


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--freeze', action='store_true')
    freeze() if cli.parse_args().freeze else run()
