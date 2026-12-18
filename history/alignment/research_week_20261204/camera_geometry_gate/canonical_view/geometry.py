"""Estimate a current external view correction from frozen patch descriptors."""

import cv2
import numpy as np


SIDE = 14
CENTERS = (np.arange(SIDE) + .5) / SIDE
GRID = np.stack(np.meshgrid(CENTERS, CENTERS), axis=-1).reshape(-1, 2)
INNER = np.array([(x, y) for x in (.2, .5, .8) for y in (.2, .5, .8)])
CORNERS = np.array([(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
IDENTITY = np.eye(3)


def map_points(coordinates, transform):
    xy1 = np.column_stack((coordinates, np.ones(len(coordinates)))) @ transform.T
    return xy1[:, :2] / xy1[:, 2:]


def warp_rgb(image, transform):
    height, width = image.shape[:2]
    pixels = np.array([[width, 0., -.5], [0., height, -.5], [0., 0., 1.]])
    return cv2.warpPerspective(image, pixels @ transform @ np.linalg.inv(pixels), (width, height),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def nearest_template(wrist, templates):
    return max(templates, key=lambda episode: (float(np.sum(wrist * templates[episode])), -episode))


def correction(observed, anchor):
    """Return observed-to-anchor image mapping or the original coordinates."""
    assert observed.shape == anchor.shape and observed.shape[0] == SIDE**2
    similarities = observed @ anchor.T
    best_anchor = similarities.argmax(axis=1)
    best_obs = similarities.argmax(axis=0)
    top_two = np.partition(similarities, -2, axis=1)[:, -2:]
    keep = (best_obs[best_anchor] == np.arange(len(observed))) & (top_two[:, 1] - top_two[:, 0] >= .015)
    src, dst = GRID[keep], GRID[best_anchor[keep]]
    evidence = dict(matches=len(src), inliers=0, applied=False)
    if len(src) < 12:
        return IDENTITY, dict(evidence, reason='few_matches')
    cv2.setRNGSeed(1649)
    transform, mask = cv2.findHomography(src, dst, cv2.RANSAC, .055, maxIters=1500, confidence=.99)
    if transform is None or not np.isfinite(transform).all():
        return IDENTITY, dict(evidence, reason='fit_failed')
    inliers = mask.ravel().astype(bool)
    evidence['inliers'] = int(inliers.sum())
    if inliers.sum() < max(10, .50 * len(src)):
        return IDENTITY, dict(evidence, reason='few_inliers')
    support = min(cv2.contourArea(cv2.convexHull(view[inliers].astype(np.float32))) for view in (src, dst))
    if support < .16 or np.linalg.det(transform) <= 0 or min(1 + CORNERS @ transform[2, :2]) < .65:
        return IDENTITY, dict(evidence, reason='poor_geometry')
    maximum = float(np.max(np.linalg.norm(map_points(CORNERS, transform) - CORNERS, axis=1)))
    mean_inner = float(np.mean(np.linalg.norm(map_points(INNER, transform) - INNER, axis=1)))
    evidence.update(maximum_corner_motion=maximum, mean_interior_motion=mean_inner)
    if maximum > .35 or mean_inner < .035:
        return IDENTITY, dict(evidence, reason='outside_motion_range')
    return transform, dict(evidence, applied=True, reason='accepted')


def fixture():
    cv2.setNumThreads(1)
    basis = np.eye(len(GRID), dtype=np.float32).reshape(SIDE, SIDE, -1)
    identity, kept = correction(basis.reshape(len(GRID), -1), basis.reshape(len(GRID), -1))
    np.testing.assert_array_equal(identity, IDENTITY)
    assert not kept['applied']
    # A one-column shift of the observation must be corrected to the left.
    observed = np.roll(basis, 1, axis=1).reshape(len(GRID), -1)
    transform, evidence = correction(observed, basis.reshape(len(GRID), -1))
    assert evidence['applied']
    np.testing.assert_allclose(map_points(INNER, transform), INNER - [1 / SIDE, 0], atol=1e-7, rtol=0)
    pixels = np.zeros((128, 128, 3), dtype=np.uint8)
    pixels[30, 40] = 255
    motion = IDENTITY.copy()
    motion[0, 2] = 12 / 128
    assert np.argwhere(warp_rgb(pixels, motion)[..., 0] == 255).tolist() == [[30, 52]]
    np.testing.assert_array_equal(warp_rgb(warp_rgb(pixels, motion), np.linalg.inv(motion)), pixels)
