"""Fit a local spatial readout from untransformed clean external images."""

from collections import defaultdict
from pathlib import Path
import os
import sys

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from .geometry import Gripper
from . import sweep


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'visual_lock.json'
GEOMETRY_RESULT = HERE / 'CPU_7589474/verified.json'
DINO = sweep.prior.WEEK.parent / 'assets/facebook/dinov2-with-registers-base'
LANDMARKS = ('grip_site', 'flange', 'finger_1_pad', 'finger_2_pad')
GRID = (np.arange(32, dtype=np.float32) + .5) * 4.
PIXELS = np.stack(np.meshgrid(GRID, GRID), axis=-1).reshape(-1, 2)
BATCH = 8
DIM = 128
RIDGE = .015
SIGMA = 4.


def affine(angle_deg, offset):
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, -s], [s, c]])
    center = np.full(2, 64.)
    return np.column_stack([r, np.asarray(offset) + center - r @ center])


WARP = dict(clean=affine(0., [0., 0.]), translated=affine(0., [8., -6.]), rotated=affine(5., [-6., 5.]))


def transformed(points, matrix):
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]


def decoded(score):
    peak = np.argmax(score, axis=1)
    pixel = PIXELS[peak]
    neighbors = (np.abs(pixel[:, None, :] - PIXELS[None]) <= 8.).all(axis=2)
    weight = np.square(np.maximum(score - np.max(score, axis=1, keepdims=True)*.35, 0.)) * neighbors
    mass = weight.sum(axis=1, keepdims=True)
    return np.where(mass > 1e-12, (weight @ PIXELS) / np.maximum(mass, 1e-12), pixel)


def fixture():
    v = np.array([[64., 64.], [80., 56.]])
    np.testing.assert_allclose(transformed(v, WARP['clean']), v)
    np.testing.assert_allclose(transformed(v, WARP['translated']) - v, [[8., -6.], [8., -6.]])
    targets = PIXELS[[149, 700]]
    grid = np.exp(-np.square(PIXELS[None] - targets[:, None]).sum(axis=-1) / (2 * SIGMA**2))
    np.testing.assert_allclose(decoded(grid), targets, atol=1e-5)


def freeze():
    fixture()
    geometry = read(GEOMETRY_RESULT)
    assert geometry['lock'] == sha(sweep.LOCK) and geometry['training_episodes'] == 308
    assert len(geometry['kinematics']) == 10 and geometry['plus_inputs'] == 0
    source_plan = sweep.prior.WEEK.parent / 'v320_contact_lead_visual_probe/plan.json'
    split = read(sweep.prior.MANIFEST)
    assert split['original_clean_only'] and split['plus_rows'] == 0
    assert sum(len(row['validation']) for row in split['tasks'].values()) == 70
    paths = [HERE / 'visual_protocol.md', Path(__file__), HERE / 'READOUT.sbatch',
             GEOMETRY_RESULT, sweep.LOCK, source_plan, DINO / 'config.json', DINO / 'model.safetensors']
    sources = dict(read(sweep.LOCK)['sources'], **{str(path): sha(path) for path in paths})
    write(LOCK, dict(sources=sources, expected_train=308, expected_validation=70, plus_inputs=0,
                     validation_only_affine={key: value.tolist() for key, value in WARP.items()},
                     train_augmentation=False, coordinate_gate_px=2., finetune_encoder=False,
                     data_manifest=str(source_plan)))
    print('Locked frozen visual calibration readout', sha(LOCK), flush=True)


def padded_picture(picture, matrix):
    from PIL import Image

    inv = np.linalg.inv(np.vstack([matrix, [0., 0., 1.]]))[:2]
    data = Image.fromarray(picture).transform((128, 128), Image.Transform.AFFINE, inv.reshape(-1), Image.Resampling.BILINEAR)
    return np.asarray(data).copy()


def samples(task, name, plan, split, camera, model):
    import h5py
    from research_week_20261204.scene_visual.validate import RangeFile

    source = plan['tasks'][str(task)]
    wanted = set(split['train'] if name == 'train' else split['validation'])
    records = [row for row in source['samples'] if row['episode'] in wanted]
    assert {row['episode'] for row in records} == wanted and len(records) == len(wanted)
    folder = sweep.prior.LIBRARY / f'task_{task}'
    with (np.load(folder / 'library.npz', allow_pickle=False) as bank,
          RangeFile(source['url'], byte_limit=256*1024**2) as stream, h5py.File(stream, 'r') as db):
        holdout_points = read(folder / 'validation_labels.json') if name == 'validation' else None
        if holdout_points is not None:
            assert sha(folder / 'validation_labels.json') == read(folder / 'verified.json')['labels']
        for row in records:
            e = row['episode']
            assert row['split'] == name
            raw = db['data'][row['raw_demo']]
            action = raw['actions'][:]
            if name == 'train':
                np.testing.assert_array_equal(action[1:], bank[f'e{e}_cmd'])
            for time in sweep.TIME:
                if time >= len(action) - 1 or np.any(action[1:time+1, 6] > 0):
                    break
                hand = np.r_[raw['obs/ee_states'][time], raw['obs/gripper_states'][time]]
                if name == 'train':
                    np.testing.assert_array_equal(hand, bank[f'e{e}_pose'][time])
                points = model.world_points(hand)
                nominal, depth = sweep.project(camera, points, sweep.CHANGES['identity'])
                xy = 128. - nominal
                picture = np.ascontiguousarray(raw['obs/agentview_rgb'][time][::-1, ::-1])
                assert picture.shape == (128, 128, 3) and picture.dtype == np.uint8
                scene = None if holdout_points is None else np.array(holdout_points[str(e)])
                yield dict(task=task, episode=e, frame=int(time), picture=picture, world=points, robot=xy,
                           depth=depth, scene=scene)


def batches(data, size):
    chunk = []
    for item in data:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def features(model, projection, images):
    import torch
    from torch.nn import functional as F

    rgb = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to('cuda', dtype=torch.float32) / 255.
    resized = F.interpolate(rgb, (448, 448), mode='bilinear', align_corners=False)
    standardized = (resized - rgb.new_tensor([.485, .456, .406])[None, :, None, None]) / rgb.new_tensor([.229, .224, .225])[None, :, None, None]
    values = model(pixel_values=standardized).last_hidden_state[:, 1+model.config.num_register_tokens:]
    assert values.shape == (len(images), 1024, 768)
    vectors = F.layer_norm(values.float(), (768,)) @ projection
    return F.normalize(vectors - vectors.mean(dim=1, keepdim=True), dim=-1)


def fit(model, projection, dataset):
    import torch

    gram = torch.zeros((4, DIM, DIM), dtype=torch.float64, device='cuda')
    cross = torch.zeros((4, DIM), dtype=torch.float64, device='cuda')
    prior = defaultdict(list)
    episode_ids = set()
    frames = 0
    counts = np.zeros(4, dtype=np.int64)
    for task, rows in dataset:
        for batch in batches(rows, BATCH):
            design = features(model, projection, [row['picture'] for row in batch]).double()
            points = np.array([row['robot'] for row in batch])
            distances = np.square(points[:, :, None] - PIXELS[None, None]).sum(axis=-1)
            target = np.exp(-distances/(2*SIGMA**2))
            valid = np.array([sweep.in_frame(row['robot'], row['depth']) for row in batch])
            for landmark in range(4):
                indices = np.flatnonzero(valid[:, landmark])
                if not len(indices):
                    continue
                x = design[indices].reshape(-1, DIM)
                y = torch.as_tensor(target[indices, landmark].reshape(-1), dtype=torch.float64, device='cuda')
                gram[landmark] += x.T @ x
                cross[landmark] += x.T @ y
                counts[landmark] += len(indices)
            for row in batch:
                episode_ids.add(row['episode'])
                prior[(task, row['frame'])].append(row['robot'])
            frames += len(batch)
        print('Landmark training task', task, 'frames', frames, 'episodes', len(episode_ids), flush=True)
    assert (counts >= 308).all()
    penalty = torch.diagonal(gram, dim1=-2, dim2=-1).mean(dim=1) * RIDGE
    design = gram + torch.eye(DIM, dtype=gram.dtype, device='cuda')[None]*penalty[:, None, None]
    weights = torch.linalg.solve(design, cross).float().T.contiguous()
    return weights, frames, counts, episode_ids, {key: np.mean(value, axis=0) for key, value in prior.items()}


def readout(model, projection, weights, dataset, train_prior):
    examples, trajectories = [], defaultdict(list)
    for task, camera, rows in dataset:
        for batch in batches(rows, BATCH):
            for condition, matrix in WARP.items():
                inputs = [row['picture'] if condition == 'clean' else padded_picture(row['picture'], matrix) for row in batch]
                score = (features(model, projection, inputs) @ weights).transpose(1, 2).cpu().numpy()
                for row, heatmaps in zip(batch, score, strict=True):
                    target = transformed(row['robot'], matrix)
                    visible = sweep.in_frame(target, row['depth'])
                    estimate = decoded(heatmaps)
                    closest = max(frame for frame in sweep.TIME if frame <= row['frame'] and (task, frame) in train_prior)
                    prior = train_prior[(task, closest)]
                    for k in np.flatnonzero(visible):
                        examples.append(dict(task=task, episode=row['episode'], frame=row['frame'], condition=condition,
                                             landmark=LANDMARKS[k], true_xy=target[k].tolist(), estimate_xy=estimate[k].tolist(),
                                             distance_px=float(np.linalg.norm(estimate[k] - target[k])),
                                             clean_coordinate_prior_px=float(np.linalg.norm(prior[k] - target[k]))))
                    trajectories[(task, row['episode'], condition)].append((row['frame'], row['world'][visible],
                                                                            128. - estimate[visible], row['scene'], camera))
        print('Visual landmark validation task', task, 'visible estimates', len(examples), flush=True)
    paired = []
    for (task, episode, condition), history in trajectories.items():
        scene, camera = history[0][3:]
        nominal, depth = sweep.project(camera, scene, sweep.CHANGES['identity'])
        target = transformed(128. - nominal, WARP[condition])
        valid = sweep.in_frame(target, depth)
        if not valid.any():
            continue
        for window in (0, 16, 32):
            past = [(world, image) for frame, world, image, _, _ in history if frame <= window]
            world, image = (np.concatenate(column, axis=0) for column in zip(*past))
            predicted = 128. - sweep.predict(camera, world, image, scene[valid])
            error = np.linalg.norm(predicted - target[None, valid], axis=2).mean(axis=1)
            paired.append(dict(task=task, episode=episode, condition=condition, horizon=window, anchors=len(world),
                               **dict(zip(sweep.METHODS, error.tolist(), strict=True))))
    return examples, paired


def run():
    import torch
    from transformers import Dinov2WithRegistersModel

    plan = read(LOCK)
    assert all(sha(Path(path)) == value for path, value in plan['sources'].items())
    assert 'H100' in torch.cuda.get_device_name(0) and os.environ['SLURM_JOB_ID']
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out = HERE / f"visual_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    manifest, partition = read(Path(plan['data_manifest'])), read(sweep.prior.MANIFEST)['tasks']
    calibration = read(sweep.CALIBRATION)['camera_calibration']
    gripper = Gripper(sweep.GRIPPER_XML)
    network, info = Dinov2WithRegistersModel.from_pretrained(str(DINO), local_files_only=True, output_loading_info=True)
    assert not any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    network = network.cuda().eval().requires_grad_(False)
    projection = torch.randn((768, DIM), generator=torch.Generator().manual_seed(61032)).cuda()/DIM**.5
    cameras = {int(t): calibration[split['instruction']]['geometry']['external'] for t, split in partition.items()}

    with torch.no_grad():
        training = ((int(t), samples(int(t), 'train', manifest, split, cameras[int(t)], gripper)) for t, split in partition.items())
        weights, frames, counts, training_ids, prior = fit(network, projection, training)
        assert len(training_ids) == plan['expected_train']
        checkpoint = out / 'head.npz'
        np.savez_compressed(checkpoint, weights=weights.cpu().numpy(), projection=projection.cpu().numpy())
        write(out / 'fit.json', dict(lock=sha(LOCK), clean_training_frames=frames, train_episodes=sorted(training_ids),
                                      landmark_labels=counts.tolist(), checkpoint=sha(checkpoint), plus_training_inputs=0,
                                      transformed_training_frames=0, frozen_encoder=True))
        validation = ((int(t), cameras[int(t)], samples(int(t), 'validation', manifest, split, cameras[int(t)], gripper))
                      for t, split in partition.items())
        estimates, scene = readout(network, projection, weights, validation, prior)
    val_ids = {row['episode'] for row in estimates}
    assert len(val_ids) == plan['expected_validation'] and not training_ids & val_ids
    metrics = {}
    for condition in WARP:
        per_landmark = {}
        for landmark in LANDMARKS:
            rows = [row for row in estimates if row['condition'] == condition and row['landmark'] == landmark]
            x, y = [np.array([row[key] for row in rows]) for key in ('distance_px', 'clean_coordinate_prior_px')]
            per_landmark[landmark] = dict(n=len(rows), median_px=float(np.median(x)), q90_px=float(np.quantile(x, .9)),
                                         position_prior_median_px=float(np.median(y)))
        paths = [row for row in scene if row['condition'] == condition and row['horizon'] == 32]
        reprojection = {key: float(np.median([row[key] for row in paths])) for key in sweep.METHODS}
        metrics[condition] = dict(landmarks=per_landmark, scene_median_px=reprojection, scene_episodes=len(paths))
    good = all(value['median_px'] <= plan['coordinate_gate_px'] for condition in metrics.values() for value in condition['landmarks'].values())
    transferred = all(value['scene_median_px']['camera_pose'] < value['scene_median_px']['nominal']
                      for condition, value in metrics.items() if condition != 'clean')
    unique = {(row['episode'], row['frame']) for row in estimates if row['condition'] == 'clean'}
    write(out / 'verified.json', dict(lock=sha(LOCK), fit=sha(out / 'fit.json'), checkpoint=sha(checkpoint), metrics=metrics,
                                     validation_episodes=sorted(val_ids), original_validation_frames=len(unique),
                                     per_landmark=estimates, scene_reprojection=scene, gate_passed=good and transferred,
                                     plus_training_inputs=0, new_policy_updates=0, new_policy_rollouts=0))
    print('Verified original RGB readout', metrics, 'gate', good and transferred, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'freeze':
        freeze()
    else:
        assert sys.argv[1] == 'run'
        run()
