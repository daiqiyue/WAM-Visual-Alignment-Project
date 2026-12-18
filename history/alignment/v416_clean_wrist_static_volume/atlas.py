"""Reconstruct persistent 3D scene colors from registered original clean wrist frames."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from v33.common import digest, now, sha, write
from v401_wrist_surface_atlas import preflight as tabletop


BASE = Path(__file__).resolve().parent
CELL = .035
MIN_EPISODES = 5
MAX_COLOR_SPREAD = 18
TABLE_BAND = .04
DEPTH_TOLERANCE = .025
GRID = tabletop.GRID


def calibration(pose, rig):
    view = rig['wrist']
    origin, rotation = tabletop.geometry.stereo.camera.camera(pose, view)
    return origin, rotation, 2 * np.tan(np.deg2rad(view['fovy'] / 2))


def backproject(z, origin, rotation, spread, uv=tabletop.CENTRES):
    local = np.column_stack(((.5 - uv) * (spread * z[:, None]), -z))
    return local @ rotation.T + origin


def project(points, origin, rotation, spread):
    local = (points - origin) @ rotation
    z = -local[:, 2]
    visible = z > .06
    uv = .5 - local[visible, :2] / (spread * z[visible, None])
    inside = ((uv >= 0) & (uv < 1)).all(axis=1)
    cols, rows = np.floor(uv[inside] * GRID).astype(int).T
    tokens = rows * GRID + cols
    indices = np.flatnonzero(visible)[inside]
    ordered = np.argsort(z[indices], kind='stable')
    cells, first = np.unique(tokens[ordered], return_index=True)
    nearest = indices[ordered[first]]
    return cells, nearest, z[nearest]


def fixture():
    origin = np.array([.03, -.11, .3])
    basis = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    z = np.linspace(.2, 1., GRID**2)
    p = backproject(z, origin, basis, .8)
    cells, indices, distance = project(p, origin, basis, .8)
    np.testing.assert_array_equal(cells, np.arange(GRID**2))
    np.testing.assert_array_equal(indices, cells)
    np.testing.assert_allclose(distance, z)
    new = backproject(np.array([.1]), origin, basis, .8, tabletop.CENTRES[[0]])
    _, ids, distance = project(np.vstack([p, new]), origin, basis, .8)
    assert ids[0] == GRID**2 and abs(distance[0] - .1) < 1e-10


def fit(data, episodes, truth, selected, labels, rigs):
    banks = [defaultdict(lambda: defaultdict(list)) for _ in range(10)]
    for (episode, frame), rgb, pose in tabletop.samples(data, selected):
        record, depth_z, hit = truth[episode, frame]
        assert record['split'] == episodes[episode]['split'] == 'train'
        rig, _ = rigs[episodes[episode]['instruction']]
        protected = cv2.dilate(labels[episode, frame].reshape(GRID, GRID).astype('uint8'),
                               np.ones((3, 3), dtype='uint8')).ravel() > 0
        keep = hit & ~protected & (depth_z > .06) & (depth_z < 1.5)
        points = backproject(depth_z[keep], *calibration(pose, rig), tabletop.CENTRES[keep])
        cells = np.floor(points / CELL).astype('int64')
        entry = banks[record['task']]
        colors = tabletop.blocks(rgb)[keep]
        for cell, pos, color in zip(cells, points, colors, strict=True):
            entry[tuple(cell)][episode].append(np.r_[pos, color])

    result = {}
    for t, voxels in enumerate(banks):
        kept = []
        for cell, group in sorted(voxels.items()):
            if len(group) < MIN_EPISODES:
                continue
            values = np.asarray([np.median(samples, axis=0) for samples in group.values()])
            low, center, high = np.quantile(values, [.1, .5, .9], axis=0)
            if np.max(high[3:] - low[3:]) <= MAX_COLOR_SPREAD:
                kept.append(np.r_[center, len(group)])
        result[t] = np.asarray(kept).reshape(-1, 7)
    assert any(v.shape[0] for v in result.values())
    return result


def validate(root, episodes, truth, held, annotations, rigs, model):
    rows = []
    for (episode, frame), rgb, pose in tabletop.samples(root, held):
        record, depth_z, hit = truth[episode, frame]
        assert record['split'] == episodes[episode]['split'] == 'validation'
        rig, plane = rigs[episodes[episode]['instruction']]
        points = model[record['task']]
        cells, ids, predicted = project(points[:, :3], *calibration(pose, rig))
        table_support = abs(points[ids, 2] - plane) <= TABLE_BAND
        fg = annotations[episode][frame].ravel()[cells]
        measured = hit[cells]
        delta = abs(depth_z[cells] - predicted)
        agreed = measured & (delta <= DEPTH_TOLERANCE)
        pixel_error = abs(tabletop.blocks(rgb)[cells].astype(float) - points[ids, 3:6]).mean(axis=1)
        selected = {}
        for name, keep in (('all', np.ones(cells.shape, dtype=bool)), ('table', table_support), ('beyond_table', ~table_support)):
            kept = keep & agreed & ~fg
            known = keep & measured
            selected[name] = dict(projected=int(keep.sum()), measured_depth=int(known.sum()),
                                  depth_agreement=int((keep & agreed).sum()), known_background=int(kept.sum()),
                                  projected_foreground=int((keep & fg).sum()),
                                  atlas_behind_actual=int((known & (predicted - depth_z[cells] > DEPTH_TOLERANCE)).sum()),
                                  median_color_error=float(np.median(pixel_error[kept])) if kept.any() else None)
        rows.append(dict(task=record['task'], episode=episode, frame=frame, parts=selected))
    assert len(rows) == 246
    return rows


def run():
    fixture()
    cv2.setNumThreads(1)
    geometry = tabletop.geometry
    data, episodes, truth, annotations, _, held, _, sources = tabletop.depth.scopes()
    labels = tabletop.training_foreground(episodes)
    selected = sorted(k for k, (record, _, _) in truth.items() if record['split'] == 'train' and k in labels)
    assert selected and {k[0] for k in selected}.isdisjoint(k[0] for k in held)
    baseline = tabletop.BASE / 'verified.json'
    original = tabletop.read(baseline)
    assert {(r['episode'], r['frame']) for r in original['rows']} == set(held)
    sources.update({str(f): sha(f) for f in (Path(__file__), BASE / 'CPU.sbatch', geometry.CLEAN, geometry.MASKS,
                                            geometry.stereo.PLANES, geometry.stereo.camera.CALIBRATION, baseline)})
    p = dict(utc=now(), choice='3D cell median color across original clean training episodes, no test images',
             sources=sources, train_frames=selected, held_frames=held, voxel_metres=CELL, episode_support=MIN_EPISODES,
             color_spread=MAX_COLOR_SPREAD, table_band_metres=TABLE_BAND, perspective_depth_tolerance=DEPTH_TOLERANCE,
             model_fit_from_original_clean_only=True, policy_updates=0, evaluation_rollouts=0)
    p['identity_sha256'] = digest(p)
    assert not (BASE / 'plan.json').exists()
    write(BASE / 'plan.json', p)
    root = geometry.ROOT / 'phase1/assets' / data['repo_id']
    rigs = geometry.rigs()
    model = fit(root, episodes, truth, selected, labels, rigs)
    path = BASE / 'atlas.npz'
    np.savez_compressed(path, **{f'task_{key}': value for key, value in model.items()})
    rows = validate(root, episodes, truth, held, annotations, rigs, model)
    totals = {}
    for area in ('all', 'table', 'beyond_table'):
        parts = [row['parts'][area] for row in rows]
        has_colors = [r['median_color_error'] for r in parts if r['median_color_error'] is not None]
        totals[area] = dict(median_projected_coverage=float(np.median([r['projected'] / GRID**2 for r in parts])),
                           median_known_background_coverage=float(np.median([r['known_background'] / GRID**2 for r in parts])),
                           frames_with_depth_matched_background=sum(r['known_background'] > 0 for r in parts),
                           frames_with_foreground_projection=sum(r['projected_foreground'] > 0 for r in parts),
                           median_clean_color_error=float(np.median(has_colors)) if has_colors else None,
                           occluded_depth=sum(r['atlas_behind_actual'] for r in parts))
    write(BASE / 'verified.json', dict(plan=p['identity_sha256'], atlas_sha256=sha(path), original_clean_only=True,
             original_train_episodes=len({e for e, _ in selected}), valid_frames=len(rows), voxels={t:len(v) for t,v in model.items()},
             totals=totals, rows=rows, tabletop_reference={
                 'median_verified_coverage': float(np.median([r['comparable'] / GRID**2 for r in original['rows']])),
                 'median_rgb_error': original['summary']['median_table_rgb_mae']},
             scored_policy_rollouts=0, optimizer_updates=0))
    print('CLEAN_WRIST_STATIC_VOLUME', totals, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fixture', 'run'))
    {'fixture': fixture, 'run': run}[parser.parse_args().stage]()
