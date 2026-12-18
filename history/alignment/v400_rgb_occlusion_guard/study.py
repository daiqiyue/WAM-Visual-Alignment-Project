"""Test a frozen wrist RGB depth guard against verified original-clean geometry."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import sys
import time

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v399_wrist_plane_support import preflight as geometry


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PLAN = BASE / 'plan.json'
DEPTH = BASE.parent / 'v227_clean_metric_geometry/admitted/verified.json'
SOURCE = BASE.parent / 'assets/depth-anything/DA3NESTED-GIANT-LARGE'
VENDOR = BASE.parent / 'vendor/S-VAM/Depth-Anything-3/src'
RESOLUTION = 252
TABLE_TOLERANCE = .025
PREFIX = 'model.da3_metric.'
read = geometry.read


def labels():
    verified = read(DEPTH)
    assert verified['only_original_clean']
    records, sources = {}, {str(DEPTH): sha(DEPTH)}
    for path, expected in verified['sources'].items():
        assert sha(path) == expected
        record = read(path)
        label_file = record['npz']
        assert sha(label_file) == record['sha256']
        sources.update({path: expected, label_file: record['sha256']})
        with np.load(label_file, allow_pickle=False) as loaded:
            for row, z, valid in zip(record['rows'], loaded['depth_quantiles'],
                                     loaded['valid_ray_fraction'], strict=True):
                if row['view'] != 'wrist_image':
                    continue
                assert row['static_world_geometry_check']['p95_metres'] < .003
                key = row['episode'], row['frame']
                assert key not in records
                records[key] = (row, z[:, 1], valid >= .75)
    return records, sources


def scopes():
    data = read(geometry.CLEAN)
    episodes = {e['episode_index']: e for e in data['episodes'] if e['length'] >= 9}
    record, sources = labels()
    train, validation = (sorted(k for k, (r, _, _) in record.items() if r['split'] == split)
                         for split in ('train', 'validation'))
    assert len(train) == 1134 and len(validation) == 246
    chosen = []
    for task in range(10):
        keys = [k for k in train if record[k][0]['task'] == task]
        first_frames = {}
        for episode, frame in keys:
            first_frames.setdefault(episode, frame)
        chosen.extend(sorted(first_frames.items())[:2])
    assert len({ep for ep, _ in chosen}) == 20
    held = {k: v for k, v in episodes.items() if v['split'] == 'validation'}
    foreground = geometry.held_annotations(read(geometry.MASKS), held)
    annotated = sorted((ep, frame) for ep, fs in foreground.items() for frame in fs)
    assert len(annotated) == 810
    assert all(episodes[k[0]]['split'] == 'train' for k in chosen)
    assert all(episodes[k[0]]['split'] == 'validation' for k in set(validation) | set(annotated))
    return data, episodes, record, foreground, sorted(chosen), validation, annotated, sources


def freeze():
    _, _, _, _, train, val, annotated, sources = scopes()
    camera = geometry.stereo.camera
    assert not PLAN.exists()
    p = dict(utc=now(), calibration=train, physical_validation=val, foreground_validation=annotated,
             inputs='original wrist RGB only for frozen metric model, current proprio for fixed table geometry',
             calibration_rule='median per-episode ratio of verified clean camera Z to DA3 focal-corrected prediction',
             teacher='frozen official DA3 nested metric branch, calibrated physical wrist focal length',
             geometry_tolerance_metres=TABLE_TOLERANCE,
             reporting='support retention and conservative foreground overlap, no image edits or deployment admission',
             sources={**sources, **{str(f): sha(f) for f in (Path(__file__), BASE/'CPU.sbatch', BASE/'GPU.sbatch',
                         BASE/'AUDIT.sbatch', geometry.CLEAN, geometry.MASKS, geometry.ATLAS, geometry.ATLAS_PROOF,
                         geometry.BASE/'verified.json', geometry.stereo.PLANES, camera.CALIBRATION, camera.AXES,
                         SOURCE/'config.json', SOURCE/'model.safetensors')}})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('RGB_DEPTH_GUARD_LOCKED', p['identity_sha256'], len(train), len(val), len(annotated), flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


def build_model():
    import torch
    from accelerate import init_empty_weights
    from omegaconf import OmegaConf
    from safetensors import safe_open

    sys.path.insert(0, str(VENDOR))
    from depth_anything_3.cfg import create_object

    config = read(SOURCE/'config.json')['config']['metric']
    with init_empty_weights(include_buffers=False):
        metric = create_object(OmegaConf.create(config))
    with safe_open(SOURCE/'model.safetensors', framework='pt', device='cpu') as archive:
        weights = {k[len(PREFIX):]: archive.get_tensor(k) for k in archive.keys() if k.startswith(PREFIX)}
        assert len(weights) == 406
        metric.load_state_dict(weights, strict=True, assign=True)
        metric.eval().requires_grad_(False).to(device='cuda', dtype=torch.float32)
    assert not torch.is_grad_enabled()
    return metric


def predict(model, images, fovy):
    import torch

    with torch.inference_mode():
        resized = np.stack([cv2.resize(x, (RESOLUTION, RESOLUTION), interpolation=cv2.INTER_AREA) for x in images])
        x = torch.from_numpy(resized).cuda().permute(0, 3, 1, 2).float() / 255
        x = ((x - x.new_tensor([.485, .456, .406])[None, :, None, None]) /
             x.new_tensor([.229, .224, .225])[None, :, None, None])
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            raw = model(x[:, None]).depth[:, 0]
        scale = (.5 * RESOLUTION / np.tan(np.deg2rad(fovy / 2))) / 300
        values = (raw.float() * scale).cpu().numpy()
    assert values.shape == (len(images), RESOLUTION, RESOLUTION)
    assert np.isfinite(values).all() and np.all(values > 0)
    return [cv2.resize(v, (256, 256), interpolation=cv2.INTER_LINEAR) for v in values], time.perf_counter() - start


def stream(root, episode, frames):
    path = root / f'videos/chunk-000/observation.images.wrist_image/episode_{episode:06d}.mp4'
    frames = set(frames)
    with av.open(str(path)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i in frames:
                frames.remove(i)
                yield i, frame.to_ndarray(format='rgb24')
                if not frames:
                    break
    assert not frames, (episode, frames)


def analytic_depth(state, rig, plane):
    wrist = rig['wrist']
    origin, rotation = geometry.stereo.camera.camera(state, wrist)
    axis = (np.arange(256) + .5) / 256
    uv = np.stack(np.meshgrid(axis, axis), axis=-1)
    tangent = 2 * np.tan(np.deg2rad(wrist['fovy'] / 2))
    denominator = ((.5 - uv) * tangent) @ rotation[2, :2] - rotation[2, 2]
    return np.divide(plane - origin[2], denominator, out=np.full((256,256), -1.), where=abs(denominator) > 1e-8)


def tiles(image):
    return np.median(cv2.resize(image, (252, 252), interpolation=cv2.INTER_AREA)
                     .reshape(14,18,14,18).transpose(0,2,1,3), axis=(2,3)).ravel()


def frequencies(raw, support, projected, grid, truth, factor):
    guarded = support & (abs(raw * factor - projected) <= TABLE_TOLERANCE)
    counts = dict(support=int(support.sum()), kept=int(guarded.sum()))
    if grid is not None:
        axis = np.floor((np.arange(256) + .5) * 14 / 256).astype(int)
        foreground = grid[axis[:,None]*14+axis[None,:]]
        counts.update(label_cells=int(grid.sum()), overlap=int((support&foreground).sum()),
                      kept_overlap=int((guarded&foreground).sum()))
    if truth is not None:
        _, z, valid = truth
        valid = valid & np.isfinite(z) & (z > 0)
        estimate = tiles(raw)
        assert valid.any()
        counts.update(raw_mae=float(np.mean(abs(estimate[valid]-z[valid]))),
                      calibrated_mae=float(np.mean(abs(factor*estimate[valid]-z[valid]))),
                      median_ratio=float(np.median(z[valid]/estimate[valid])))
    return counts


def run():
    import torch

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    p = checked()
    d, episodes, label, foreground, train, xyz, annotated, _ = scopes()
    assert [list(k) for k in train] == p['calibration'] and [list(k) for k in xyz] == p['physical_validation']
    assert [list(k) for k in annotated] == p['foreground_validation']
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    root = ROOT/'phase1/assets'/d['repo_id']
    rigs = geometry.rigs()
    with np.load(geometry.ATLAS, allow_pickle=False) as bank:
        atlas = {str(text): mask for text, mask in zip(bank['instructions'], bank['allowed'], strict=True)}
    with torch.inference_mode():
        model = build_model()
    print('FROZEN_DA3_METRIC_LOADED', flush=True)

    def collect(keys, factor):
        group = defaultdict(list)
        for ep, fr in keys:
            group[ep].append(fr)
        rows = []
        for ep, frames in sorted(group.items()):
            task = episodes[ep]
            text = task['instruction']
            rig, plane = rigs[text]
            pose = pq.read_table(root/f'data/chunk-000/episode_{ep:06d}.parquet', columns=['observation.state']).column(0)
            original = list(stream(root, ep, frames))
            assert [i for i,_ in original] == sorted(frames)
            for i in range(0, len(original), 8):
                batch = original[i:i+8]
                maps, elapsed = predict(model, [image for _, image in batch], rig['wrist']['fovy'])
                for (frame, _), raw in zip(batch, maps, strict=True):
                    state = np.asarray(pose[frame].as_py()[:6], dtype=np.float64)
                    support = geometry.wrist_plane_support(state, rig, plane, atlas[text])
                    projected = analytic_depth(state, rig, plane)
                    assert np.all(projected[support] > 0)
                    rec = frequencies(raw, support, projected, foreground.get(ep, {}).get(frame), label.get((ep, frame)), factor)
                    rows.append(dict(episode=ep, task=task['task_index'], frame=frame, batch_inference_seconds=elapsed,
                                     batch_size=len(batch), **rec))
            if len(rows) and (len(group) <= 20 or len(rows)%100 < len(frames)):
                print('CLEAN_DEPTH_GUARD_FRAMES', len(rows), len(keys), flush=True)
        return rows

    training = collect(train, 1.)
    factor = float(np.median([row['median_ratio'] for row in training]))
    assert np.isfinite(factor) and factor > 0
    write(out/'calibration.json', dict(scale=factor, rows=training))
    validation = collect(sorted(set(xyz)|set(annotated)), factor)
    write(out/'completed.json', dict(plan=p['identity_sha256'], scale=factor, training=training, validation=validation,
                                      scored_rollouts=0, optimizer_updates=0, plus_inputs=0))


def audit(job):
    slurm_done(job)
    p = checked()
    path = BASE/f'GPU_{job}/completed.json'
    raw = read(path)
    assert raw['plan'] == p['identity_sha256'] and raw['plus_inputs'] == raw['scored_rollouts'] == raw['optimizer_updates'] == 0
    assert raw['scale'] == np.median([r['median_ratio'] for r in raw['training']])
    key = lambda row: (row['episode'], row['frame'])
    assert [list(key(r)) for r in raw['training']] == p['calibration']
    foreground = [r for r in raw['validation'] if 'overlap' in r]
    depth = [r for r in raw['validation'] if 'raw_mae' in r]
    assert [list(key(r)) for r in foreground] == p['foreground_validation']
    assert [list(key(r)) for r in depth] == p['physical_validation']
    prior = {(r['episode'], r['frame']): r for r in read(geometry.BASE/'verified.json')['rows']}
    assert all(r['support'] == prior[key(r)]['support_pixels'] and
               r['overlap'] == prior[key(r)]['pixels_in_labeled_cells'] for r in foreground)
    assert all(0 <= r['kept_overlap'] <= r['overlap'] and 0 <= r['kept'] <= r['support'] for r in foreground)
    result = dict(utc=now(), plan=p['identity_sha256'], source=str(path), sha256=sha(path), scale=raw['scale'],
        train_episodes=len(raw['training']), held_foreground_frames=len(foreground), held_depth_frames=len(depth),
        foreground_overlaps_before=sum(r['overlap'] > 0 for r in foreground),
        foreground_overlaps_after=sum(r['kept_overlap'] > 0 for r in foreground),
        support_retained=sum(r['kept'] for r in foreground)/sum(r['support'] for r in foreground),
        median_raw_depth_mae_metres=float(np.median([r['raw_mae'] for r in depth])),
        median_calibrated_depth_mae_metres=float(np.median([r['calibrated_mae'] for r in depth])),
        median_foreground_batch_amortized_seconds=float(np.median([r['batch_inference_seconds']/r['batch_size'] for r in foreground])),
        optimizer_updates=0, plus_inputs=0, scored_rollouts=0)
    write(BASE/'verified.json', result)
    print('DA3_RGB_OCCLUSION_GUARD_VERIFIED', result, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode', required=True)
    modes.add_parser('freeze')
    modes.add_parser('run')
    modes.add_parser('audit').add_argument('job')
    args = vars(cli.parse_args())
    {'freeze':freeze, 'run':run, 'audit':audit}[args.pop('mode')](**args)
