"""Calibrate clean DINOv2 spatial posterior variance without changing its means."""
import json

import h5py
import numpy as np
import torch

from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, setup
from research_week_20261204.local_grasp_likelihood.geometry import predict
from research_week_20261204.scene_retrieval_alignment.fit import fold_model
from research_week_20261204.scene_visual.vision import features
from research_week_20261204.scene_visual.validate import RangeFile, load
from .selection import HERE, read, sha

W = HERE.parent
PROJECT = W.parents[1]
MODELS = W/'scene_visual/GPU_7557977'
CAMERAS = W.parent/'v142_projected_grasp/completed.json'
TASKS = W.parent/'v320_contact_lead_visual_probe/plan.json'
VIEWS = ('agentview_rgb', 'eye_in_hand_rgb')


def spatial_moments(grid, pose, cameras, model):
    means, variance = [], []
    for item in model:
        if item['fixed']:
            means.append(item['mean'])
            variance.append(0.)
            continue
        points = np.asarray(item['points'])
        patch = features(grid, pose, cameras, points)
        weight = predict(patch, np.asarray(item['prior']), item['dino'])
        center = weight @ points
        means.append(center)
        variance.append(float(weight @ np.square(points[:, :2]-center[:2]).sum(1)))
    return np.array(means), np.array(variance)


@torch.no_grad()
def main():
    alloc = setup()
    out = HERE/f"uncertainty_{alloc['JobId']}"
    out.mkdir()
    manifest = read(HERE/'uncertainty_lock.json')
    assert all(sha(p) == h for p, h in manifest.items())
    teacher = Vision()
    names = {r['task_index']: r['instruction'] for r in read(PROJECT/'dataset_split_v3.json')['episodes']
             if r['split'] == 'train'}
    camera = read(CAMERAS)['camera_calibration']
    specs = read(TASKS)['tasks']
    reference = read(MODELS/'validation_predictions.json')
    full = read(MODELS/'models.json')
    train_rows, heldout = [], {}
    for t in range(10):
        split, library = load(t)
        by = {b['e']: b for b in library}
        trains = sorted(by)
        val = split['val_ids']
        assert not set(trains) & set(val)
        geom = camera[names[t]]['geometry']
        grid, poses = {}, {}
        spec = specs[str(t)]
        with RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream, 'r') as db:
            for r in spec['samples']:
                e = r['episode']
                assert (r['split'] == 'train' and e in trains) or (r['split'] == 'validation' and e in val)
                x = db['data'][r['raw_demo']]
                poses[e] = np.r_[x['obs/ee_states'][0], x['obs/gripper_states'][0]].astype(np.float32)
                imgs = [np.ascontiguousarray(x[f'obs/{key}'][0][::-1, ::-1]) for key in VIEWS]
                grid[e] = teacher.grid(imgs)
        assert sorted(grid) == sorted(trains+val)
        for j in range(4):
            queries = trains[j::4]
            others = [e for e in trains if e not in queries]
            fit = fold_model(np.stack([by[e]['points'] for e in others]), others, grid, poses, geom)
            for e in queries:
                mu, var = spatial_moments(grid[e], poses[e], geom, fit)
                residual = np.square(mu[:, :2] - by[e]['points'][:, :2]).sum(1)
                train_rows.append(dict(task=t, episode=e, fold=j, trace=var.tolist(), squared_error=residual.tolist()))
        for e in val:
            mu, var = spatial_moments(grid[e], poses[e], geom, full[str(t)])
            np.testing.assert_allclose(mu, np.asarray(reference[str(e)]['dino']), rtol=0, atol=2e-6)
            heldout[str(e)] = dict(task=t, trace=var.tolist())
        print('posterior check', t, len(trains), len(val), flush=True)
    assert len(train_rows) == len({r['episode'] for r in train_rows}) == 308 and len(heldout) == 70
    variance = [v for row in train_rows for v in row['trace'] if v > 0]
    errors = [x for row in train_rows for v, x in zip(row['trace'], row['squared_error']) if v > 0]
    factor = float(sum(errors)/sum(variance))
    for name, data in [('crossfit.json', train_rows), ('validation_trace.json', heldout)]:
        (out/name).write_text(json.dumps(data))
    result = dict(job=alloc['JobId'], train_episodes=308, validation_episodes=70, moving_training_targets=len(errors),
                  scale=factor, assets={str(p):sha(p) for p in out.glob('*.json')},
                  protocol=sha(HERE/'uncertainty_protocol.md'))
    (out/'verified.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result, flush=True)


if __name__ == '__main__':
    main()
