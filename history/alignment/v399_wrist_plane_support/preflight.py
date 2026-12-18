"""Check whether an original-clean exterior atlas can safely support the moving wrist view."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v293_cross_view_target_agreement import screen as stereo
from v392_geometry_video_links.attention import rigs


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
CLEAN = ROOT / 'dataset_split_v3.json'
MASKS = BASE.parent / 'v201_clean_foreground_support/verified.json'
ATLAS = BASE.parent / 'v368_clean_robust_background/clean_external_atlas.npz'
ATLAS_PROOF = ATLAS.with_name('verified.json')
RESOLUTION = 256
HEIGHT_OFFSETS = (-.01, 0., .01)
GRID = 14


def wrist_plane_support(state, rig, plane, static):
    wrist, external = rig['wrist'], rig['external']
    origin, rotation = stereo.camera.camera(state, wrist)
    axis = (np.arange(RESOLUTION) + .5) / RESOLUTION
    uv = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    slope = 2 * np.tan(np.deg2rad(wrist['fovy'] / 2)) * (.5 - uv)
    rays = np.column_stack((slope, -np.ones(len(uv)))) @ rotation.T
    vertical = rays[:, 2]
    support = np.ones(len(rays), dtype=bool)
    for offset in HEIGHT_OFFSETS:
        distance = np.divide(plane + offset - origin[2], vertical, where=abs(vertical) > 1e-8,
                             out=np.full(len(rays), -1.))
        world = origin + distance[:, None] * rays
        target, visible = stereo.project(world, np.asarray(external['world_xyz']),
                                         np.asarray(external['world_rotation']), external['fovy'])
        selected = visible & (distance >= .07) & (distance <= 2.)
        coords = (target[selected] * RESOLUTION).astype(int)
        valid = np.zeros(len(rays), dtype=bool)
        valid[selected] = static[coords[:, 1], coords[:, 0]]
        support &= valid
    return support.reshape(RESOLUTION, RESOLUTION)


def fixture():
    origin, rotation = np.array([0., 0., 1.]), np.eye(3)
    rig = dict(external=dict(world_xyz=origin, world_rotation=rotation, fovy=75.),
               wrist=dict(grip_to_camera_in_hand=np.zeros(3), hand_to_camera_rotation=rotation, fovy=75.))
    static = np.zeros((RESOLUTION, RESOLUTION), dtype=bool)
    static[32:120, 45:150] = True
    state = np.r_[origin, np.zeros(3)]
    assert np.array_equal(wrist_plane_support(state, rig, .5, static), static)
    assert not wrist_plane_support(state, rig, 2., static).any()


def held_annotations(proof, held):
    grouped = defaultdict(dict)
    for path, expected in proof['sources'].items():
        assert sha(path) == expected
        annotation = read(path)
        assert sha(annotation['coverage']) == annotation['coverage_sha256']
        with np.load(annotation['coverage'], allow_pickle=False) as pack:
            for row, grid in zip(annotation['rows'], pack['coverage'], strict=True):
                if row['split'] != 'validation' or row['camera'] != 'wrist_image':
                    continue
                episode, frame = row['episode'], row['frame']
                assert held[episode]['task_index'] == annotation['task']
                combined = grouped[episode].setdefault(frame, np.zeros(GRID**2, dtype=bool))
                combined |= grid > 0
    return grouped


def summarize(rows):
    regular = [r for r in rows if r['fixed_frame']]
    checked = [r for r in rows if r['labeled_cells']]
    assert len(regular) == 142 and len({r['episode'] for r in regular}) == 71 and checked
    fraction = [r['support_pixels'] / RESOLUTION**2 for r in regular]
    collisions = sum(r['pixels_in_labeled_cells'] > 0 for r in checked)
    # This conservative coarse test can reject a mapping. It cannot certify object or arm occlusion.
    return dict(fixed_windows=len(regular), episodes=71, labeled_windows=len(checked),
                labeled_episodes=len({r['episode'] for r in checked}), overlapping_windows=collisions,
                max_pixels_in_labeled_cells=max(r['pixels_in_labeled_cells'] for r in checked),
                median_coverage=float(np.median(fraction)), coverage_at_least_10_percent=sum(f >= .1 for f in fraction),
                geometry_only_pass=bool(np.median(fraction) >= .1 and collisions == 0))


def run():
    fixture()
    atlas = read(ATLAS_PROOF)
    assert not (BASE / 'verified.json').exists()
    assert atlas['plus_inputs'] == 0 and sha(ATLAS) == atlas['artifact_sha256']
    dataset, annotations = read(CLEAN), read(MASKS)
    held = {e['episode_index']: e for e in dataset['episodes'] if e['split'] == 'validation' and e['length'] >= 9}
    assert len(held) == 71 and annotations['original_clean_only']
    plan = dict(utc=now(), frames=[.25, .75], plane_height_offsets=HEIGHT_OFFSETS,
                acceptance='median fixed-window support at least 10 percent and no support in registered foreground cells',
                inputs='current wrist pose and original-clean external static atlas with pre-existing calibration',
                measurements='wrist raster support and conservative collision with registered validation foreground grid',
                sources={str(f): sha(f) for f in (Path(__file__), CLEAN, MASKS, ATLAS, ATLAS_PROOF,
                                                stereo.PLANES, stereo.camera.CALIBRATION, stereo.camera.AXES)})
    plan['identity_sha256'] = digest(plan)
    write(BASE / 'plan.json', plan)
    labeled = held_annotations(annotations, held)
    cells = np.floor((np.arange(RESOLUTION) + .5) * GRID / RESOLUTION).astype(int)
    cell_id = cells[:, None] * GRID + cells[None, :]
    root = ROOT / 'phase1/assets' / dataset['repo_id'] / 'data/chunk-000'
    rows = []
    with np.load(ATLAS, allow_pickle=False) as raw:
        static = {str(text): mask for text, mask in zip(raw['instructions'], raw['allowed'], strict=True)}
    for episode, record in sorted(held.items()):
        text, length = record['instruction'], record['length']
        rig, plane = rigs()[text]
        pose = pq.read_table(root / f'episode_{episode:06d}.parquet', columns=['observation.state']).column(0)
        assert len(pose) == length
        fixed = {int((length - 1) * f) for f in plan['frames']}
        labels = labeled[episode]
        for frame in sorted(fixed | labels.keys()):
            state = np.asarray(pose[frame].as_py()[:6], dtype=np.float64)
            support = wrist_plane_support(state, rig, plane, static[text])
            label = labels.get(frame)
            rows.append(dict(episode=episode, task=record['task_index'], frame=frame, fixed_frame=frame in fixed,
                             support_pixels=int(support.sum()), labeled_cells=int(label.sum()) if label is not None else 0,
                             pixels_in_labeled_cells=int((support & label[cell_id]).sum()) if label is not None else None))
    summary = summarize(rows)
    write(BASE / 'verified.json', dict(utc=now(), plan=plan['identity_sha256'], summary=summary, rows=rows,
                                      input_plus_examples=0, optimizer_updates=0, scored_rollouts=0,
                                      has_physical_depth_or_occlusion=False))
    print('CLEAN_WRIST_ATLAS_GEOMETRY', summary, flush=True)


if __name__ == '__main__':
    run()
