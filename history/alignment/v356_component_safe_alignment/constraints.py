"""Closest auxiliary direction satisfying all native action constraints."""

from itertools import combinations

import numpy as np


def closest_halfspace_update(gram, initial, *, tolerance=1e-8):
    """Solve for nonnegative normal coefficients using a small KKT system.

    Normals and the input direction are normalized by the caller.  There are
    three component constraints and, optionally, the exact aggregate one.
    """
    gram = np.asarray(gram, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64)
    count = len(initial)
    if not 1 <= count <= 4 or gram.shape != (count, count):
        raise ValueError("Expected a Gram matrix for one to four action constraints")
    if not np.isfinite(gram).all() or not np.isfinite(initial).all():
        raise ValueError("Nonfinite action projection inputs")
    if not np.allclose(gram, gram.T, atol=tolerance, rtol=0):
        raise ValueError("Expected a symmetric Gram matrix")
    if np.min(initial) >= -tolerance:
        return np.zeros(count, dtype=np.float64)

    candidates = []
    for size in range(1, count + 1):
        for active in combinations(range(count), size):
            subset = list(active)
            block = gram[np.ix_(subset, subset)]
            # A dependent constraint can be represented by an independent
            # subset, including when the feasible directions form a subspace.
            if np.linalg.eigvalsh(block)[0] <= 1e-12:
                continue
            values = np.linalg.solve(block, -initial[subset])
            if np.min(values) < -tolerance:
                continue
            multipliers = np.zeros(count)
            multipliers[subset] = np.maximum(values, 0.)
            final = initial + gram @ multipliers
            if np.min(final) < -tolerance or np.max(np.abs(final[subset])) > tolerance:
                continue
            distance2 = float(multipliers @ gram @ multipliers)
            candidates.append((distance2, multipliers))
    if not candidates:
        raise ArithmeticError("Unable to verify a feasible projection for the action constraints")
    return min(candidates, key=lambda item: item[0])[1]


def self_test():
    """Verify opposing directions, redundant constraints and a nontrivial optimum."""
    axis = np.eye(3)
    opposite = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 0., 1.], [1., 0., 0.]])
    oblique = np.array([[1., 0.], [-.6, .8]])
    examples = [
        (axis, np.array([.2, .6, -.3]), np.array([.2, .6, 0.])),
        (opposite, np.array([-1., .5, -.1]), np.array([0., .5, 0.])),
        (opposite, np.array([1., .5, .1]), np.array([0., .5, .1])),
        (oblique, np.array([-1., -1.]), np.array([0., 0.])),
        (oblique, np.array([-.3, .5]), np.array([0., .5])),
        (axis, np.array([.2, .6, .3]), np.array([.2, .6, .3])),
    ]
    for normals, auxiliary, expected in examples:
        result = auxiliary + normals.T @ closest_halfspace_update(normals @ normals.T, normals @ auxiliary)
        np.testing.assert_allclose(result, expected, atol=1e-10)
        assert np.all(normals @ result >= -1e-10)
    rng = np.random.default_rng(137)
    for _ in range(120):
        normals = rng.normal(size=(4, 12))
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        auxiliary = rng.normal(size=12)
        kkt = closest_halfspace_update(normals @ normals.T, normals @ auxiliary)
        projected = auxiliary + normals.T @ kkt
        assert min(normals @ projected) >= -1e-8 and min(kkt) >= 0
        assert abs(kkt @ (normals @ projected)) < 1e-8
        assert np.linalg.norm(projected) <= np.linalg.norm(auxiliary) + 1e-8
    print("126 projection checks passed", flush=True)


if __name__ == "__main__":
    self_test()
