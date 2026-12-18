"""Fit depth along the calibrated wrist ray and score 3D error in the grip frame."""

from collections import defaultdict
import numpy as np

from v227_clean_metric_geometry.recovery.depth_readout import coefficient


CAMERA_Z_LIMITS = (.07, .70)
NEAR_TARGET_M = .12
ARMS = ("geometry", "visual", "shifted")


def camera_depth(grip_xyz, offset, ray):
    return np.sum((grip_xyz - offset) * ray, axis=-1) / np.sum(np.square(ray), axis=-1)


def geometry(task, tiles, rays, proprio):
    n = len(tiles)
    y, x = np.divmod(np.asarray(tiles), 14)
    a, b = x / 6.5 - 1, y / 6.5 - 1
    coordinates = np.stack([a, b, a * a, a * b, b * b], axis=-1)
    return np.concatenate([np.broadcast_to(np.eye(10)[task], (n, 10)), coordinates, rays,
                           np.broadcast_to(proprio, (n, 8))], axis=1)


def designs(data):
    return dict(geometry=data["geometry"], **{name: np.c_[data["geometry"], data[name]] for name in ARMS[1:]})


def fit(data):
    _, inverse, counts = np.unique(data["episodes"], return_inverse=True, return_counts=True)
    mass = 1. / counts[inverse]
    physical_depth = camera_depth(data["targets"], data["offset"], data["rays"])
    assert np.isfinite(physical_depth).all() and (physical_depth >= CAMERA_Z_LIMITS[0] - 1e-7).all()
    np.testing.assert_allclose(data["offset"] + physical_depth[:, None] * data["rays"], data["targets"], atol=2e-7)
    return {name: coefficient(inputs, physical_depth, mass) for name, inputs in designs(data).items()}


def scope(errors, mask, group):
    groups = defaultdict(list)
    for i in np.flatnonzero(mask):
        groups[int(group[i])].append(i)
    if not groups:
        return dict(tiles=0, episodes=0)
    metrics = {name: np.asarray([error[indices].mean() for indices in groups.values()]) for name, error in errors.items()}
    draws = np.random.default_rng(237).integers(0, len(groups), (10000, len(groups)))
    comparisons = {}
    for name in ("geometry", "shifted"):
        delta = metrics["visual"] - metrics[name]
        comparisons[name] = dict(candidate_minus_reference_m=float(delta.mean()),
                                 episode_95_m=np.quantile(delta[draws].mean(1), [.025, .975]).tolist())
    return dict(tiles=int(mask.sum()), episodes=len(groups), mean_3d_distance_m={k: float(v.mean()) for k,v in metrics.items()},
                paired_vs=comparisons)


def score(data, weights):
    values = {}
    for name, inputs in designs(data).items():
        depth = np.clip(inputs @ weights[name], *CAMERA_Z_LIMITS)
        points = data["offset"] + data["rays"] * depth[:, None]
        values[name] = np.linalg.norm(points - data["targets"], axis=-1)
    return dict(all=scope(values, np.ones(len(data["targets"]), dtype=bool), data["episodes"]),
                near_gripper=scope(values, np.linalg.norm(data["targets"],axis=-1) <= NEAR_TARGET_M, data["episodes"]),
                by_task={str(t): scope(values, data["task"] == t, data["episodes"]) for t in range(10)})


def self_test():
    ray = np.array([[.1, .1, -.8], [-.5, .4, -.6]])
    offset = np.array([.02, -.04, .02])
    truth = np.array([.1, .2])
    target = offset + truth[:, None] * ray
    np.testing.assert_allclose(camera_depth(target, offset, ray), truth, atol=1e-10)
    assert geometry(4, [0, 195], ray, np.ones(8)).shape == (2, 26)
    scores = scope(dict(visual=np.array([0., 0., 1.]), geometry=np.ones(3), shifted=np.ones(3)),
                   np.ones(3, dtype=bool), np.array([1, 1, 2]))
    assert scores["mean_3d_distance_m"]["visual"] == .5
