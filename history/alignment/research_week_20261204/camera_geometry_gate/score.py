"""Read agreement between the two views in the existing clean scene model."""

import numpy as np
from scipy.special import softmax, xlogy

from research_week_20261204.local_grasp_likelihood.geometry import project, sample_grid


CAMERAS = ('external', 'wrist')
MIN_MUTUAL_SUPPORT = 0.8


def split_logits(design, coefficients):
    features = np.asarray(design)
    scale = np.asarray(coefficients['scale'])
    weights = np.asarray(coefficients['weights'])
    assert features.ndim == 2 and features.shape[1] == len(scale) == len(weights)
    assert features.shape[1] % 2 == 0 and np.all(scale > 0)
    centered = (features - features.mean(axis=0)) / scale
    return (centered * weights).reshape(len(features), 2, -1).sum(axis=-1)


def view_evidence(grid, pose, cameras, model):
    assert grid.shape == (2, 14, 14, 32)
    landmarks = {}
    for item in model:
        if item['fixed']:
            continue
        points = np.asarray(item['points'])
        coords, visible = zip(*(project(points, pose, cameras, name) for name in CAMERAS))
        design = np.column_stack([sample_grid(plane, uv, mask) for plane, uv, mask in zip(grid, coords, visible)])
        landmarks[item['name']] = (np.asarray(item['prior']), split_logits(design, item['dino']), np.stack(visible, axis=1))
    return landmarks


def discrepancy(prior, logits, visible):
    common = np.all(visible, axis=1)
    if np.mean(common) < MIN_MUTUAL_SUPPORT:
        return None
    assert (prior[common] > 0).all()
    p, q = softmax(np.log(prior[common, None]) + logits[common], axis=0).T
    midpoint = (p + q) / 2
    divergence = .5 * np.sum(xlogy(p, p) - xlogy(p, midpoint) + xlogy(q, q) - xlogy(q, midpoint)) / np.log(2)
    assert -1e-12 <= divergence <= 1 + 1e-12
    return float(np.clip(divergence, 0, 1))


def scene_score(pair, wrist_pair=None):
    """Pair evidence at inference, or exchange wrists for the clean diagnostic."""
    scores = {}
    for name, (prior, logits, visible) in pair.items():
        if wrist_pair is not None:
            peer_prior, peer_logits, peer_visible = wrist_pair[name]
            np.testing.assert_array_equal(prior, peer_prior)
            logits = np.column_stack((logits[:, 0], peer_logits[:, 1]))
            visible = np.column_stack((visible[:, 0], peer_visible[:, 1]))
        value = discrepancy(prior, logits, visible)
        if value is not None:
            scores[name] = value
    return max(scores.values()) if scores else None, scores


def fixtures():
    prior = np.array([.25, .5, .25])
    logits = np.array([[0., 6.], [0., 0.], [6., 0.]])
    visible = np.ones((3, 2), dtype=bool)
    assert discrepancy(prior, np.column_stack((logits[:, 0], logits[:, 0])), visible) == 0
    assert discrepancy(prior, logits, visible) > .9
    assert discrepancy(prior, logits, np.zeros_like(visible)) is None
    assert scene_score({}) == (None, {})
    features = np.random.default_rng(233).normal(size=(3, 6))
    coef = dict(scale=[1., 2., 1., 2., 1., 2.], weights=[.3, .1, 3., -.7, 2., -5.])
    original = ((features - features.mean(0)) / coef['scale']) @ coef['weights']
    np.testing.assert_allclose(split_logits(features, coef).sum(axis=-1), original, rtol=0, atol=1e-12)
