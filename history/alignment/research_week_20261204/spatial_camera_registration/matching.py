"""Robust nominal-to-observed similarity from dense references and a robot landmark."""

import numpy as np


WIDTH = 128.
GRID = np.stack(np.meshgrid((np.arange(32) + .5) * 4., (np.arange(32) + .5) * 4.), axis=-1).reshape(-1, 2)
CORNERS = np.array([[0., 0.], [0., WIDTH], [WIDTH, 0.], [WIDTH, WIDTH]])
INTERIOR = np.array([(x, y) for x in (26, 64, 102) for y in (26, 64, 102)])
IDENTITY = np.array([[1., 0., 0.], [0., 1., 0.]])
SUPPORT_RADIUS = 6.
LANDMARK_RADIUS = 7.
MAX_CORNER_SHIFT = 84.
MIN_INTERIOR_SHIFT = 3.5


def transform(points, matrix):
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]


def coordinates(uv, visible, camera, matrix):
    if camera != 'external' or np.array_equal(matrix, IDENTITY):
        return uv, visible
    shifted = transform(uv * WIDTH, matrix) / WIDTH
    return shifted, visible & np.isfinite(shifted).all(axis=1) & (shifted >= 0.).all(axis=1) & (shifted < 1.).all(axis=1)


def complex_points(xy):
    return xy[..., 0] + 1j * xy[..., 1]


def matrix_from_similarity(scale, offset):
    return np.array([[scale.real, -scale.imag, offset.real], [scale.imag, scale.real, offset.imag]])


def match(query, references, observed_flange):
    """Select at most one match per query point and prefer spatially spread support."""
    candidates = []
    for location, reference in enumerate(references):
        similarity = query @ reference['external'].T
        best_reference = similarity.argmax(axis=1)
        best_query = similarity.argmax(axis=0)
        first = similarity[np.arange(len(GRID)), best_reference]
        second = np.partition(similarity, -2, axis=1)[:, -2]
        keep = (best_query[best_reference] == np.arange(len(GRID))) & (first >= .30) & (first - second >= .021)
        if observed_flange is not None:
            keep &= np.linalg.norm(GRID - observed_flange, axis=1) > 15.
        keep &= np.linalg.norm(GRID[best_reference] - reference['flange'], axis=1) > 15.
        for i in np.flatnonzero(keep):
            candidates.append((float(first[i] + .5 * (first[i] - second[i])), int(i), int(best_reference[i]), location))
    candidates.sort(reverse=True)
    used = set()
    cells = {}
    kept = []
    for score, i, j, reference in candidates:
        cell = tuple((GRID[i] // 24).astype(int))
        if i in used or cells.get(cell, 0) >= 4:
            continue
        used.add(i)
        cells[cell] = cells.get(cell, 0) + 1
        kept.append((GRID[j], GRID[i], score, reference))
        if len(kept) >= 96:
            break
    return (np.asarray([row[0] for row in kept]).reshape(-1, 2), np.asarray([row[1] for row in kept]).reshape(-1, 2),
            np.asarray([row[2] for row in kept]), np.asarray([row[3] for row in kept], dtype=int))


def fit(source, target, confidence, flange=None):
    """Fit a similarity with deterministic hypotheses and robust weighted refinement."""
    count = len(source)
    status = dict(matches=count, anchored=flange is not None, applied=False)
    if count < 8:
        return IDENTITY, dict(status, reason='few_matches')
    x, y = complex_points(source), complex_points(target)
    i, j = np.triu_indices(count, 1)
    usable = np.abs(x[j] - x[i]) >= 24
    i, j = i[usable], j[usable]
    slope = (y[j] - y[i]) / (x[j] - x[i])
    offset = y[i] - slope * x[i]
    if flange is not None:
        x0, y0 = complex_points(np.asarray(flange))
        spread = np.abs(x - x0) >= 24
        slope = np.r_[slope, (y[spread] - y0) / (x[spread] - x0)]
        offset = np.r_[offset, y0 - slope[len(i):] * x0]
    valid = (np.abs(slope) >= .60) & (np.abs(slope) <= 1.60) & (np.abs(np.angle(slope)) <= np.pi / 4.)
    if flange is not None:
        valid &= np.abs(slope * x0 + offset - y0) <= LANDMARK_RADIUS
    slope, offset = slope[valid], offset[valid]
    if not len(slope):
        return IDENTITY, dict(status, reason='no_plausible_hypothesis')
    residual = np.abs(slope[:, None] * x + offset[:, None] - y)
    supporters = residual <= SUPPORT_RADIUS
    confidence = np.clip(confidence, .30, 1.)
    scores = supporters @ confidence - .018 * (np.minimum(residual, SUPPORT_RADIUS) @ confidence)
    best = int(np.argmax(scores))
    slope, offset, inliers = slope[best], offset[best], supporters[best]
    for _ in range(2):
        if inliers.sum() < 8:
            return IDENTITY, dict(status, reason='few_inliers', inliers=int(inliers.sum()))
        u, v, weights = x[inliers], y[inliers], confidence[inliers]
        if flange is not None:
            # A single known robot point must not outweigh widespread scene evidence.
            u, v, weights = np.r_[u, x0], np.r_[v, y0], np.r_[weights, 1.5]
        um, vm = np.average(u, weights=weights), np.average(v, weights=weights)
        slope = np.vdot(u - um, weights * (v - vm)) / np.dot(weights, np.abs(u - um) ** 2)
        offset = vm - slope * um
        errors = np.abs(slope * x + offset - y)
        inliers = errors <= SUPPORT_RADIUS
    if inliers.sum() < max(8, .23 * count):
        return IDENTITY, dict(status, reason='few_inliers', inliers=int(inliers.sum()))
    spread = min(float(np.sqrt(max(0., np.linalg.eigvalsh(np.cov(view[inliers].T))[0]))) for view in (source, target))
    matrix = matrix_from_similarity(slope, offset)
    corners = float(np.linalg.norm(transform(CORNERS, matrix) - CORNERS, axis=1).max())
    motion = float(np.linalg.norm(transform(INTERIOR, matrix) - INTERIOR, axis=1).mean())
    status.update(inliers=int(inliers.sum()), spread=spread, max_corner_px=corners, interior_motion_px=motion,
                  fit_median_px=float(np.median(errors[inliers])), scale=float(np.abs(slope)), angle_deg=float(np.rad2deg(np.angle(slope))))
    if flange is not None:
        status['flange_error_px'] = float(np.abs(slope * x0 + offset - y0))
        if status['flange_error_px'] > LANDMARK_RADIUS:
            return IDENTITY, dict(status, reason='flange_inconsistent')
    if spread < 11. or not .60 <= np.abs(slope) <= 1.60 or abs(np.angle(slope)) > np.pi / 4. or corners > MAX_CORNER_SHIFT:
        return IDENTITY, dict(status, reason='insufficient_spread_or_motion')
    if motion < MIN_INTERIOR_SHIFT:
        return IDENTITY, dict(status, reason='near_identity')
    return matrix, dict(status, applied=True, reason='accepted')


def fixtures():
    source = np.array([(x, y) for x in (20., 45., 70., 95.) for y in (20., 45., 70., 95.)])
    truth = matrix_from_similarity(.9 + .2j, 10. - 5j)
    target = transform(source, truth)
    flange = np.array([[64., 12.], transform([[64., 12.]], truth)[0]])
    damaged = target.copy()
    damaged[[0, 5, 9]] += [[20., 30.], [-24., 15.], [-29., -11.]]
    for constraint in (None, flange):
        result, evidence = fit(source, damaged, np.ones(len(source)), constraint)
        assert evidence['applied'] and evidence['inliers'] == 13
        np.testing.assert_allclose(result, truth, atol=1e-10)
    result, evidence = fit(source, source, np.ones(len(source)))
    assert not evidence['applied'] and evidence['reason'] == 'near_identity'
    np.testing.assert_array_equal(result, IDENTITY)
    uv = np.array([[.4, .5], [.99, .9]])
    visible = np.ones(len(uv), dtype=bool)
    assert coordinates(uv, visible, 'wrist', truth)[0] is uv
    np.testing.assert_allclose(coordinates(uv, visible, 'external', truth)[0], transform(uv * WIDTH, truth) / WIDTH)
