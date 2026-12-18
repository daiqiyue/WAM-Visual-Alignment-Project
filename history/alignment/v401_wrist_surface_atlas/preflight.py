"""Fit a wrist-observed tabletop atlas from physically registered clean frames."""

from collections import defaultdict
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from v33.common import digest, now, sha, write
from v400_rgb_occlusion_guard import study as depth


BASE = Path(__file__).resolve().parent
GRID = 14
CELL = .02
MIN_EPISODES = 3
RAY_TOLERANCE = .015
RGB_SPREAD = 18
axis = (np.arange(GRID) + .5) / GRID
CENTRES = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
RASTER = (np.arange(256) + .5) / 256
RASTER_UV = np.stack(np.meshgrid(RASTER, RASTER), axis=-1)
read = depth.read
geometry = depth.geometry


def layout(pose, rig, world_plane, uv):
    wrist = rig['wrist']
    origin, rotation = geometry.stereo.camera.camera(pose, wrist)
    k = 2 * np.tan(np.deg2rad(wrist['fovy'] / 2))
    rays = np.concatenate(((.5 - uv) * k, -np.ones((*uv.shape[:-1], 1))), axis=-1) @ rotation.T
    z = np.divide(world_plane - origin[2], rays[..., 2], where=abs(rays[..., 2]) > 1e-8,
                  out=np.full(rays.shape[:-1], -1.))
    xy = origin[:2] + z[..., None] * rays[..., :2]
    valid = (z >= .07) & (z <= 1.5)
    return np.floor(xy / CELL).astype('int64'), z, valid


def id_grid(xy):
    assert np.all(abs(xy) < 2048)
    return (xy[..., 0] + 2048) * 4096 + xy[..., 1] + 2048


def fixture():
    pose = np.r_[0., 0., 1., 0., 0., 0.]
    rig = dict(wrist=dict(fovy=75., hand_to_camera_rotation=np.eye(3), grip_to_camera_in_hand=np.zeros(3)))
    cells, z, valid = layout(pose, rig, .5, CENTRES)
    np.testing.assert_allclose(z, .5)
    assert valid.all() and np.unique(id_grid(cells)).size == 196
    assert not layout(pose, rig, 2., CENTRES)[2].any()


def training_foreground(episodes):
    bank = {}
    proof = read(geometry.MASKS)
    assert proof['original_clean_only']
    for file, checksum in proof['sources'].items():
        assert sha(file) == checksum
        labels = read(file)
        assert sha(labels['coverage']) == labels['coverage_sha256']
        with np.load(labels['coverage'], allow_pickle=False) as a:
            for row, support in zip(labels['rows'], a['coverage'], strict=True):
                if row['split'] == 'train' and row['camera'] == 'wrist_image':
                    ep, frame = row['episode'], row['frame']
                    assert episodes[ep]['split'] == 'train'
                    bank.setdefault((ep, frame), np.zeros(GRID**2, dtype=bool))[:] |= support > 0
    return bank


def screen(atlas, xy, valid):
    ids = id_grid(xy[valid])
    mask = np.zeros_like(valid)
    mask[valid] = np.isin(ids, atlas)
    return mask


def samples(root, keys):
    for episode, group in groupby(keys, lambda key: key[0]):
        frames = [f for _, f in group]
        path = root/f'data/chunk-000/episode_{episode:06d}.parquet'
        states = pq.read_table(path, columns=['observation.state']).column(0)
        for frame, image in depth.stream(root, episode, frames):
            yield (episode, frame), image, np.asarray(states[frame].as_py()[:6], dtype=np.float64)


def blocks(rgb):
    c = (CENTRES * 256).astype(int)
    return rgb[c[:, 1], c[:, 0]]


def run():
    fixture()
    cv2.setNumThreads(1)
    data, episodes, truth, held_labels, _, held, _, sources = depth.scopes()
    train_labels = training_foreground(episodes)
    fit = sorted(key for key, (entry, _, _) in truth.items()
                 if entry['split'] == 'train' and key in train_labels)
    assert fit and set(e for e, _ in fit).isdisjoint({e for e, _ in held})
    sources.update({str(p): sha(p) for p in (Path(__file__), BASE/'CPU.sbatch', geometry.CLEAN, geometry.MASKS,
                                            geometry.BASE/'verified.json', geometry.stereo.PLANES,
                                            geometry.stereo.camera.CALIBRATION, geometry.ATLAS)})
    p = dict(utc=now(), training_views=fit, independent_views=held, sources=sources, table_cell_m=CELL,
             min_episode_support=MIN_EPISODES, stability_rgb_10_90_max=RGB_SPREAD, depth_tolerance_m=RAY_TOLERANCE,
             inputs='same original clean wrist frames, state, independently verified clean depth and foreground labels',
             new_rollouts=0, policy_optimizer_updates=0)
    p['identity_sha256'] = digest(p)
    assert not (BASE/'plan.json').exists()
    write(BASE/'plan.json', p)
    root = geometry.ROOT/'phase1/assets'/data['repo_id']
    rigs = geometry.rigs()
    collection = defaultdict(lambda: defaultdict(list))
    accepted = set()
    for key, image, pose in samples(root, fit):
        episode, _ = key
        entry, measured, hit = truth[key]
        text = episodes[episode]['instruction']
        xy, predicted, valid = layout(pose, *rigs[text], CENTRES)
        protected = cv2.dilate(train_labels[key].reshape(GRID, GRID).astype('uint8'), np.ones((3, 3), 'uint8')).ravel() > 0
        valid &= hit & ~protected & (abs(measured - predicted) <= RAY_TOLERANCE)
        if valid.any():
            accepted.add(episode)
        for cell, color in zip(id_grid(xy[valid]), blocks(image)[valid], strict=True):
            collection[(entry['task'], cell)][episode].append(color)
    colors = {task: {} for task in range(10)}
    for (task, cell), group in collection.items():
        if len(group) >= MIN_EPISODES:
            per_episode = [np.median(values, axis=0) for values in group.values()]
            low, center, high = np.quantile(per_episode, (.1, .5, .9), axis=0)
            if np.max(high - low) <= RGB_SPREAD:
                colors[task][int(cell)] = center.tolist()
    ids = {task: np.array(sorted(bank), dtype=np.int64) for task, bank in colors.items()}
    assert all(len(v) for v in ids.values())
    write(BASE/'clean_atlas.json', dict(plan=p['identity_sha256'], supported_train_episodes=len(accepted), cells=colors))
    old = {(r['episode'], r['frame']): r for r in read(geometry.BASE/'verified.json')['rows']}
    label_axis = np.floor(RASTER*GRID).astype(int)
    label_ids = label_axis[:,None]*GRID+label_axis[None,:]
    rows = []
    for key, image, pose in samples(root, held):
        ep, frame = key
        entry, true_z, valid_z = truth[key]
        task = entry['task']
        rig, plane = rigs[episodes[ep]['instruction']]
        raster, _, valid = layout(pose, rig, plane, RASTER_UV)
        support = screen(ids[task], raster, valid)
        xy, centre_z, valid = layout(pose, rig, plane, CENTRES)
        comparable = screen(ids[task], xy, valid) & valid_z & (abs(true_z - centre_z) <= RAY_TOLERANCE)
        actual = blocks(image)[comparable]
        reference = np.asarray([colors[task][cell] for cell in id_grid(xy[comparable])]).reshape(-1, 3)
        fg = held_labels[ep][frame][label_ids]
        rows.append(dict(episode=ep, frame=frame, task=task, support=int(support.sum()),
            previous_support=old[key]['support_pixels'], overlap=int((support & fg).sum()),
            previous_overlap=old[key]['pixels_in_labeled_cells'], comparable=len(reference),
            known_table_rgb_mae=float(np.mean(abs(actual-reference))) if len(reference) else None))
    assert len(rows) == 246
    summary = dict(training_episodes=len({key[0] for key in fit}), support_episodes=len(accepted),
        registered_held=len(rows), atlas_cells={t:len(c) for t,c in colors.items()},
        previous_median_coverage=float(np.median([r['previous_support'] / 256**2 for r in rows])),
        wrist_median_coverage=float(np.median([r['support'] / 256**2 for r in rows])),
        previous_overlap_frames=sum(r['previous_overlap'] > 0 for r in rows),
        wrist_overlap_frames=sum(r['overlap'] > 0 for r in rows),
        verified_table_centres=sum(r['comparable'] for r in rows),
        median_table_rgb_mae=float(np.median([r['known_table_rgb_mae'] for r in rows if r['comparable']])) )
    write(BASE/'verified.json', dict(plan=p['identity_sha256'], prior='original external atlas reprojected via v399',
          summary=summary, rows=rows, no_plus_inputs=True, scored_rollouts=0, policy_optimizer_updates=0))
    print('CLEAN_WRIST_SURFACE_ATLAS', summary, flush=True)


if __name__ == '__main__':
    run()
