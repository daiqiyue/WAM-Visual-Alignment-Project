"""Read clean local wrist motion from the action-facing video times."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v124_future_noise_medoid.screen import checked as base_plan, restore
from v133_new_visual_motion.probe import average_precision, external_tokens, fit_predict, nonvisual

from .mine import BASE, GRID, OFFSETS, TARGETS


PLAN = BASE / 'probe_plan.json'
ARMS = {
    'pose_task_grid': (0,),
    'wrist_current': (0, 1),
    'wrist_current_and_future': (0, 1, 2),
    'external_current_and_future': (0, 3, 4),
}


def wrist_tokens(tensor):
    wrist = tensor.float().reshape(2, 14, 28, tensor.shape[-1])[:, :, 14:]
    return wrist.reshape(2, GRID, 2, GRID, 2, tensor.shape[-1]).mean(dim=(2, 4)).flatten(1, 2)


def fingerprint(model, names):
    parameters = dict(model.named_parameters())
    checksum = hashlib.sha256()
    for name in names:
        checksum.update(name.encode())
        checksum.update(parameters[name].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return checksum.hexdigest()


def self_test():
    test = torch.zeros(2, 14, 28, 1)
    test[:, :, :14] = 99
    test[0, :2, 14:16] = 3
    test[1, 2:4, 18:20] = 8
    actual = wrist_tokens(test.reshape(1, 784, 1)).squeeze(-1)
    assert actual[0, 0] == 3 and actual[1, 9] == 8 and torch.count_nonzero(actual) == 2
    assert external_tokens(test.reshape(1, 784, 1)).min() == 99
    assert mae(np.ones((2, 2)), np.zeros((2, 2))) == 1.
    layer = torch.nn.Linear(3, 2)
    names = tuple(name for name, param in layer.named_parameters() if param.requires_grad)
    expected = fingerprint(layer, names)
    layer.requires_grad_(False)
    assert fingerprint(layer, names) == expected
    layer.bias.data.add_(1.)
    assert fingerprint(layer, names) != expected


def freeze():
    assert not PLAN.exists()
    self_test()
    targets = read(TARGETS)
    assert targets['identity_sha256'] == digest({k: v for k, v in targets.items() if k != 'identity_sha256'})
    assert targets['clean_only'] and targets['no_simulator_state_or_Plus_used']
    assert all(sha(p) == h for p, h in targets['sources'].items())
    source = base_plan()
    sets = targets['dataset']
    p = dict(utc=now(), native=source['checkpoint_sha256'], validation_windows=142, train_windows=924,
             train_episode_count=308, validation_episode_count=71,
             split_episode_sha256={k: digest(sorted({r['episode_index'] for r in rows})) for k, rows in sets.items()},
             clean_only=True, real_future_in_features=False, arms={name: list(indices) for name, indices in ARMS.items()},
             rule='Compare two-channel pixel MAE on cells with cycle-consistent tracks at each horizon. Also report movement ranking on the same tracked cells.',
             sources={str(path): sha(path) for path in (Path(__file__), BASE/'PROBE_GPU.sbatch', TARGETS,
                      BASE/'mine.py', ROOT/'alignment/v133_new_visual_motion/probe.py', ROOT/'dataset_split_v3.json')})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(k) == v for k, v in p['sources'].items())
    self_test()
    return p


@torch.no_grad()
def features(rt, split, rows, projection):
    data = Windows(split)
    arrays = []
    for index, row in enumerate(rows):
        spec = {k: row[k] for k in ('episode_index', 'frame', 'task_index', 'split')}
        assert row['index'] == index and spec['split'] == split
        current = data.at(spec)['current']
        values, mapping = rt.action_conditioning_pass(current, 136000 + index)
        assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
        assert mapping['camera_order'] == ['external', 'wrist'] and values[17].shape == (1, 784, 2048)
        wrist = (wrist_tokens(values[17]) @ projection).cpu().numpy()
        external = (external_tokens(values[17]) @ projection).cpu().numpy()
        arrays.append([nonvisual(current.proprio, row['task_index']), *wrist, *external])
        if (index + 1) % 50 == 0:
            print('TRACK_READOUT', split, index+1, flush=True)
    return [np.stack(items) for items in zip(*arrays, strict=True)], data.coverage_report()


def target(rows, offset):
    labels, masks = [], []
    for row in rows:
        value = row['labels'][str(offset)]['value']
        labels.append(value['residual'] if value else np.zeros((GRID**2, 2)))
        masks.append(np.asarray(value['support']) > 0 if value else np.zeros(GRID**2, dtype=bool))
    return np.asarray(labels), np.asarray(masks)


def mae(actual, expected):
    return float(np.abs(actual - expected).mean())


def measure(pred, expected, mask, rows):
    truth, estimates = expected[mask], pred[mask]
    errors = np.linalg.norm(truth - estimates, axis=1)
    moving = np.linalg.norm(truth, axis=1) >= 2.
    ranking = np.argsort(-np.linalg.norm(estimates, axis=1), kind='stable')
    per_episode = {}
    for index, row in enumerate(rows):
        valid = mask[index]
        ep = str(row['episode_index'])
        if valid.any():
            difference = np.abs(pred[index][valid] - expected[index][valid]).ravel()
            per_episode.setdefault(ep, []).extend(difference.tolist())
    return dict(vector_endpoint_error_px=float(errors.mean()), per_coordinate_MAE_px=mae(truth, estimates),
        moving_vector_endpoint_error_px=float(errors[moving].mean()) if moving.any() else None,
        moving_average_precision=average_precision(moving[ranking]),
        moving_prevalence=float(moving.mean()), valid_cells=len(truth), moving_cells=int(moving.sum()),
        per_episode_pixel_MAE={k: float(np.mean(v)) for k, v in per_episode.items()})


@torch.no_grad()
def run():
    dev = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, native = checked(), base_plan()
    assert native['checkpoint_sha256'] == p['native']
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    rt = restore(out / 'runtime', native)
    names = tuple(name for name, param in rt.model.named_parameters() if param.requires_grad)
    assert len(names) == 336
    fingerprint_before = fingerprint(rt.model, names)
    rt.model.eval().requires_grad_(False)
    train, val = (read(TARGETS)['dataset'][split] for split in ('train', 'validation'))
    assert len(train) == p['train_windows'] and len(val) == p['validation_windows']
    projection = torch.randn((2048, 64), generator=torch.Generator().manual_seed(136)).cuda() / 8.
    train_x, train_coverage = features(rt, 'train', train, projection)
    val_x, val_coverage = features(rt, 'validation', val, projection)
    assert train_coverage['unique_episodes'] == 308 and val_coverage['unique_episodes'] == 71
    assert not set(train_coverage['episodes']) & set(val_coverage['episodes'])
    result = {}
    for offset in OFFSETS:
        y, train_mask = target(train, offset)
        y_val, val_mask = target(val, offset)
        assert train_mask.sum() >= 100 and val_mask.sum() >= 50
        scale = np.maximum(y[train_mask].std(axis=0), .1)
        metrics = {'zero_residual': measure(np.zeros_like(y_val), y_val, val_mask, val)}
        for name, indices in ARMS.items():
            design = np.concatenate([train_x[i] for i in indices], axis=2)
            held = np.concatenate([val_x[i] for i in indices], axis=2)
            pred = fit_predict(design, y / scale, train_mask, held) * scale
            assert np.isfinite(pred).all()
            metrics[name] = measure(pred, y_val, val_mask, val)
        result[str(offset)] = dict(train_pixels_scale=scale.tolist(), metrics=metrics)
    assert fingerprint(rt.model, names) == fingerprint_before and rt.teacher is None
    receipt = dict(utc=now(), job=job, node=dev['NodeList'], status='completed_clean_track_readout',
        plan_sha256=p['identity_sha256'], results=result, clean_training_windows=924, clean_validation_windows=142,
        trainable_weights_unchanged=True, new_updates=0, new_rollouts=0, no_Plus_access=True)
    write(out / 'completed.json', receipt)
    print({offset: {arm: stats['per_coordinate_MAE_px'] for arm, stats in row['metrics'].items()}
           for offset, row in result.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--freeze', action='store_true')
    freeze() if cli.parse_args().freeze else run()
