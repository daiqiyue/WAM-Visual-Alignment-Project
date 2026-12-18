"""Compare geometry and localized policy features on contact-site heatmaps."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from v204_local_foreground_alignment.fit import weight_by_episode


GRID = 14
PIXELS = 256
CELLS = np.stack(np.unravel_index(np.arange(GRID**2), (GRID, GRID)), axis=-1)
XY = (CELLS[:, ::-1] + .5) / GRID
TARGET_SIGMA = .75 / GRID
L2 = .04


def fields(dataset, rows, centre, scale):
    """All predictors depend on current silhouettes, coordinates or visual tokens."""
    geometry = dataset["geometry"]
    context = np.clip((geometry - centre) / scale, -5, 5)
    displacement = (XY[None] - geometry[:, None, :2]) * GRID
    displacement = np.clip(displacement, -6, 6)
    dx, dy = displacement.transpose(2, 0, 1)
    properties = []
    valid = []
    for row in rows:
        ids, masses = (np.asarray(v) for v in row["mask"])
        distance = np.abs(CELLS[:, None] - CELLS[ids][None]).max(axis=-1).min(axis=-1)
        mass = np.zeros(GRID**2)
        mass[ids] = masses
        properties.append(np.stack([mass, distance == 1, distance == 0], axis=-1))
        valid.append(distance <= 1)
    features = np.concatenate([
        np.stack([dx, dy, dx**2, dy**2, dx*dy], axis=-1),
        dx[..., None]*context[:, None], dy[..., None]*context[:, None],
        np.asarray(properties),
    ], axis=-1)
    return features, np.asarray(valid)


def heatmap(x, mask, labels):
    logits = x @ labels
    logits[~mask] = -np.inf
    logprob = logits - logsumexp(logits, axis=1, keepdims=True)
    return logprob, np.exp(logprob)


def targets(labels, mask):
    teacher_distance = (XY[None, :, None] - labels.reshape(-1, 1, 2, 2))**2
    logits = -teacher_distance.sum(-1) / (2 * TARGET_SIGMA**2)
    logits[~mask] = -np.inf
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def fit(features, mask, target, weight):
    shape = features.shape[-1], 2
    x = features.reshape(-1, shape[0])
    weight = weight / weight.sum()

    def objective(flat):
        beta = flat.reshape(shape)
        logprob, prob = heatmap(features, mask, beta)
        nll = -(target * np.where(mask[..., None], logprob, 0)).sum((1, 2))
        delta = (prob - target) * weight[:, None, None]
        grad = x.T @ delta.reshape(-1, 2) + L2 * beta
        return float(nll @ weight + L2/2 * np.sum(beta**2)), grad.ravel()

    run = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                   options={"maxiter":160, "ftol":1e-9})
    assert run.success, run.message
    return run.x.reshape(shape)


def compare(train, held, train_rows, held_rows):
    centre = train["geometry"].mean(0)
    scale = np.maximum(train["geometry"].std(0), 1e-4)
    tx, tm = fields(train, train_rows, centre, scale)
    vx, vm = fields(held, held_rows, centre, scale)
    training_visual = train["dense"].astype(np.float64)
    held_visual = held["dense"].astype(np.float64)
    vc = training_visual[tm].mean(0)
    vs = np.maximum(training_visual[tm].std(0), 1e-4)

    def standardized(value):
        return np.clip((value-vc)/vs, -5, 5)

    def both(geometry, visual):
        return np.concatenate([geometry, standardized(visual)], axis=-1)

    w = weight_by_episode(train["episode"], np.ones(len(train_rows)))
    truth, val = targets(train["labels"], tm), targets(held["labels"], vm)
    geom_fit = fit(tx, tm, truth, w)
    vision_fit = fit(both(tx, training_visual), tm, truth, w)
    wrong = np.roll(held_visual.reshape(-1, GRID, GRID, held_visual.shape[-1]), (5,7), axis=(1,2))
    guesses = {
        "geometry": heatmap(vx, vm, geom_fit),
        "geometry_and_visual": heatmap(both(vx, held_visual), vm, vision_fit),
        "shifted_visual": heatmap(both(vx, wrong.reshape(held_visual.shape)), vm, vision_fit),
    }
    ids = [np.flatnonzero(held["episode"] == ep) for ep in np.unique(held["episode"])]
    error = {}
    points = held["labels"].reshape(-1, 2, 2)
    for name,(logprob, prob) in guesses.items():
        expected = prob.transpose(0,2,1) @ XY
        px = PIXELS * np.linalg.norm(expected - points, axis=-1)
        nll = -(val * np.where(vm[..., None], logprob, 0)).sum(1)
        error[name] = {k: np.asarray([values[i].mean(0) for i in ids]) for k,values in
                       (("pixel",px),("nll",nll))}
    delta = (error["geometry_and_visual"]["pixel"] - error["geometry"]["pixel"]).mean(-1)
    sampled = np.random.default_rng(21309).integers(0,len(ids),size=(10000,len(ids)))
    return {
        "episodes": len(ids),
        "windows": len(held_rows),
        "teacher_sigma_tiles": TARGET_SIGMA * GRID,
        "mean_per_finger": {k:{m:v.mean(0).tolist() for m,v in metrics.items()} for k,metrics in error.items()},
        "paired_visual_minus_geometry_px": float(delta.mean()),
        "paired_episode95": np.quantile(delta[sampled].mean(1), [.025,.975]).tolist(),
    }
