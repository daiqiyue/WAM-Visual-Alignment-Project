"""Mine clean wrist-image motion beyond a robust common affine warp."""

from collections import Counter
import os
from pathlib import Path

import av
import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
TARGETS = BASE / 'targets.json'
SIZE = 224
GRID = 7
OFFSETS = (4, 8)
MIN_MATCHES = 24
MIN_INLIER_FRACTION = 0.35
FB_LIMIT = 1.25
RANSAC_PIXELS = 2.0


def wrist_frames(root, episode, indices):
    path = root / 'videos/chunk-000/observation.images.wrist_image' / f'episode_{episode:06d}.mp4'
    with av.open(str(path)) as source:
        assert round(float(source.streams.video[0].average_rate)) == 20
        result = {}
        for index, frame in enumerate(source.decode(video=0)):
            if index in indices:
                rgb = cv2.resize(frame.to_ndarray(format='rgb24'), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                result[index] = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            if index == max(indices):
                break
    assert set(result) == indices
    return result


def reduce_tracks(start, destination, affine):
    cells = np.clip(start.astype(np.int32) // (SIZE // GRID), 0, GRID - 1)
    index = cells[:, 1] * GRID + cells[:, 0]
    expected = start @ affine[:, :2].T + affine[:, 2]
    residual = destination - expected
    values = np.zeros((GRID**2, 2), dtype=np.float32)
    global_flow = np.zeros_like(values)
    support = np.bincount(index, minlength=GRID**2)
    for cell in np.flatnonzero(support):
        take = index == cell
        values[cell] = np.median(residual[take], axis=0)
        global_flow[cell] = np.median((expected - start)[take], axis=0)
    return values, global_flow, support


def tracking(first, second, keypoints):
    if keypoints is None or len(keypoints) < MIN_MATCHES:
        return None, 'too_few_detected_points'
    params = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    forward, status, _ = cv2.calcOpticalFlowPyrLK(first, second, keypoints, None, **params)
    if forward is None or status is None:
        return None, 'forward_tracking_failed'
    keep = status.ravel().astype(bool) & np.isfinite(forward[:, 0]).all(axis=1)
    initial, forward = keypoints[keep], forward[keep]
    if len(initial) < MIN_MATCHES:
        return None, 'too_few_forward_tracks'
    backward, status, _ = cv2.calcOpticalFlowPyrLK(second, first, forward, None, **params)
    if backward is None or status is None:
        return None, 'backward_tracking_failed'
    points, target = initial[:, 0], forward[:, 0]
    cycle = np.linalg.norm(backward[:, 0] - points, axis=1)
    valid = status.ravel().astype(bool) & (cycle <= FB_LIMIT)
    valid &= ((target >= 0) & (target < SIZE)).all(axis=1)
    points, target = points[valid], target[valid]
    if len(points) < MIN_MATCHES:
        return None, 'too_few_cycle_consistent_tracks'
    # Limit which local structures may determine the global registration.
    cv2.setRNGSeed(136)
    affine, inliers = cv2.estimateAffine2D(points, target, method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_PIXELS, maxIters=2000, confidence=.99, refineIters=10)
    if affine is None or inliers is None or not np.isfinite(affine).all():
        return None, 'affine_fit_failed'
    consensus = float(inliers.mean())
    fitted_points = points[inliers.ravel().astype(bool)]
    large_enough = len(np.unique((fitted_points // (SIZE // GRID)).astype(int), axis=0)) >= 7
    if consensus < MIN_INLIER_FRACTION or not large_enough:
        return None, 'weak_or_local_affine_consensus'
    residual, common, support = reduce_tracks(points, target, affine)
    return dict(residual=np.round(residual, 5).tolist(), global_flow=np.round(common, 5).tolist(), support=support.tolist(),
                cycle_consistent_tracks=int(len(points)), affine_inlier_fraction=consensus, affine=affine.tolist()), None


def self_test():
    rng = np.random.default_rng(136)
    image = cv2.GaussianBlur(rng.integers(0, 256, (SIZE, SIZE), dtype=np.uint8), (3, 3), 0.)
    affine = np.array([[1., 0., 3.], [0., 1., -2.]])
    shifted = cv2.warpAffine(image, affine, (SIZE, SIZE))
    first = cv2.goodFeaturesToTrack(image, 360, .012, 4.)
    result, failure = tracking(image, shifted, first)
    assert result is not None and failure is None
    assert np.allclose(np.asarray(result['affine'])[:, 2], affine[:, 2], atol=.3)
    available = np.asarray(result['support']) > 0
    assert np.abs(np.asarray(result['residual'])[available]).mean() < .2
    points = np.array([[1, 2], [33, 40], [34, 41]], dtype=np.float32)
    follow = points + [3, -2]
    follow[1:] += [1, 2]
    residual, global_flow, support = reduce_tracks(points, follow, affine)
    assert support[8] == 2 and support[0] == 1 and support.sum() == 3
    assert np.array_equal(residual[8], [1., 2.]) and np.array_equal(residual[0], [0., 0.])
    assert np.array_equal(global_flow[0], [3., -2.])
    assert tracking(image, image, None) == (None, 'too_few_detected_points')
    return {'shared_affine_removes_known_camera_shift': True, 'local_residual_preserved_and_cell_checked': True,
            'insufficient_tracks_marked_missing': True}


def rows_for(data):
    rows = []
    for number, ep in enumerate(data.episodes, 1):
        length = ep['length']
        fractions = (.18, .50, .78) if data.split == 'train' else (.25, .75)
        frames = [int((length - 1) * fraction) for fraction in fractions]
        indices = {base + offset for base in frames for offset in (0, *OFFSETS) if base + offset < length}
        video = wrist_frames(data.root, ep['episode_index'], indices)
        for frame in frames:
            source = video[frame]
            keypoints = cv2.goodFeaturesToTrack(source, 360, .012, 4.)
            labels = {}
            for offset in OFFSETS:
                if frame + offset in video:
                    value, failure = tracking(source, video[frame + offset], keypoints)
                else:
                    value, failure = None, 'end_of_episode'
                labels[str(offset)] = dict(value=value, reason=failure)
            rows.append(dict(index=len(rows), episode_index=ep['episode_index'], task_index=ep['task_index'],
                             split=data.split, frame=frame, labels=labels))
        if number % 50 == 0:
            print('WRIST_TRACKS', data.split, number, flush=True)
    return rows


def describe(rows):
    result = {}
    for offset in map(str, OFFSETS):
        available = [r for r in rows if r['labels'][offset]['value'] is not None]
        values = [r['labels'][offset]['value'] for r in available]
        assert values
        cells = np.array([value['support'] for value in values]) > 0
        residual = np.array([value['residual'] for value in values])[cells]
        common = np.array([value['global_flow'] for value in values])[cells]
        size = np.linalg.norm(residual, axis=1)
        result[offset] = dict(accepted=len(values), episodes=len({r['episode_index'] for r in available}),
            by_task=Counter(r['task_index'] for r in available), valid_cells=int(cells.sum()),
            cells_with_local_motion_ge_2_px=int((size >= 2.).sum()),
            residual_median_pixels=float(np.median(size)), common_shift_median_pixels=float(np.median(np.linalg.norm(common, axis=1))),
            affine_inlier_median=float(np.median([v['affine_inlier_fraction'] for v in values])),
            unavailable=Counter(r['labels'][offset]['reason'] for r in rows if r['labels'][offset]['reason']))
    return result


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not TARGETS.exists()
    cv2.setNumThreads(1)
    tests = self_test()
    sets = {name: rows_for(Windows(name)) for name in ('train', 'validation')}
    assert [len(sets[name]) for name in ('train', 'validation')] == [924, 142]
    assert not {r['episode_index'] for r in sets['train']} & {r['episode_index'] for r in sets['validation']}
    record = dict(utc=now(), job=os.environ['SLURM_JOB_ID'], clean_only=True, sources={
        str(path): sha(path) for path in (Path(__file__), ROOT/'dataset_split_v3.json', ROOT/'alignment/v3/data.py')},
        coverage={name: describe(rows) for name, rows in sets.items()}, dataset=sets, grid=GRID, offsets=list(OFFSETS),
        no_simulator_state_or_Plus_used=True, tests=tests)
    record['identity_sha256'] = digest(record)
    write(TARGETS, record)
    print(record['coverage'], flush=True)


if __name__ == '__main__':
    run()
