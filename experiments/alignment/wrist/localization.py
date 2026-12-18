"""Readout fit, location loss and gradient isolation check from the wrist experiments."""
from collections import Counter
import numpy as np
import torch
from scipy.spatial.transform import Rotation

GRID = (np.stack(np.meshgrid(np.arange(14), np.arange(14)), axis=-1).reshape(-1, 2) + .5) / 14
LOGIT_SCALE = 8.
FEATURE_WIDTH = 64
PROJECTION_SEED = 18201
VIEWS = ("external", "wrist")

def pose(state):
    # Use the relative orientation's rotation matrix to avoid quaternion sign ambiguity.
    rotation = Rotation.from_rotvec(state[..., 3:6]).as_matrix().reshape(-1, 9)
    return np.concatenate((state[..., :3], rotation, state[..., 6:]), axis=-1).astype(np.float32)

def direct_wrist(gradient):
    v=gradient.reshape(2,14,2,14,2048)
    assert bool(v[0,:,1].any()) and not bool(v[0,:,0].any()) and not bool(v[1].any())

def assert_reader(rt, item, seed, expected):
    native = rt.model.action_model.native
    captured = []
    handle = native.model.transformer_blocks[0].register_forward_pre_hook(
        lambda _m, _a, kw: captured.append(kw['encoder_hidden_states'].detach()), with_kwargs=True)
    try:
        rt.predict_action(item['current'], seed)
    finally:
        handle.remove()
    assert len(captured) == 4 and all(torch.equal(memory, expected) for memory in captured)

def label_density(rows):
    centers = (np.asarray([r['centers'] for r in rows]) + .5) / 256.
    xy = centers.swapaxes(1, 2)
    distance = np.square(xy[:, :, :, None] - GRID).sum(axis=-1)
    return np.exp(-distance / (2 * (.65 / 14) ** 2)).sum(axis=2)


def ridge(x, y, w, penalty):
    # Keep the intercept unpenalized and use an absolute scale floor.
    w = w / w.sum()
    mean = w @ x
    centered = x - mean
    scale = np.maximum(np.sqrt(w @ np.square(centered)), .04)
    normalized = centered / scale
    average = w @ y
    strength = normalized.T @ (w[:, None] * normalized)
    coefficient = np.linalg.solve(strength + penalty * np.eye(x.shape[1]), normalized.T @ (w[:, None] * (y - average)))
    return mean, scale, average, coefficient


def predict(x, fit):
    mean, scale, average, coefficient = fit
    return average + ((x - mean) / scale) @ coefficient


def weight_by_episode(episode):
    counts = Counter(episode.tolist())
    return np.asarray([1 / counts[i] for i in episode])


def visual_design(features):
    centered = GRID - .5
    return np.concatenate([features, features * centered[:, 0, None], features * centered[:, 1, None]], axis=-1)


def extract(runtime, data, windows, projection):
    import torch
    from torch.nn.functional import layer_norm

    features = np.empty((len(windows), 2, 196, FEATURE_WIDTH), dtype=np.float32)
    states = []
    with torch.no_grad():
        for i, window in enumerate(windows):
            item = data.at(window)
            observation = item['current']
            seed = 176000 + 10000 * window['episode_index'] + window['frame']
            hidden, meta = runtime.action_conditioning_pass(observation, seed)
            assert not meta['GT_future_in_condition'] and meta['camera_order'] == list(VIEWS)
            memory = runtime.memories(hidden, observation)[0]
            assert memory.shape == (1, 784, 2048)
            if i == 0:
                assert_reader(runtime, item, seed, memory)
            grid = memory.reshape(2, 14, 2, 14, 2048)[0].permute(1, 0, 2, 3).reshape(2, 196, 2048).float()
            reduced = layer_norm(grid, (2048,)) @ projection
            reduced = reduced - reduced.mean(dim=1, keepdim=True)
            features[i] = torch.nn.functional.normalize(reduced, dim=-1).cpu().numpy()
            states.append(pose(observation.proprio[None])[0])
            if (i + 1) % 100 == 0:
                print(f'{window["split"]} features {i + 1}/{len(windows)}', flush=True)
    return np.stack(states), features

def fit_wrist(states, features, tasks, episodes, density):
    fitted = {}
    for task in sorted(set(tasks)):
        keep = tasks == task
        x, feat, demos, y = states[keep], features[keep, 1], episodes[keep], density[keep, 1]
        weights = weight_by_episode(demos)
        fold = np.searchsorted(np.unique(demos), demos) % 5
        prior = ridge(x, y, weights, .1)
        baseline = np.empty_like(y)
        for i in range(5):
            valid = fold == i
            assert valid.any()
            fit = ridge(x[~valid], y[~valid], weights[~valid], .1)
            baseline[valid] = predict(x[valid], fit)
        tokens = visual_design(feat).reshape(len(x) * len(GRID), -1)
        residual = ridge(tokens, (y - baseline).reshape(-1, 1), np.repeat(weights, len(GRID)), .25)
        fitted[int(task)] = (prior, residual)
    return fitted


def scores(memory, proprio, projection, fitted):
    import torch
    from torch.nn import functional as F

    prior, (mean, std, bias, coefficients) = fitted
    geometry = predict(pose(proprio[None]), prior)[0]
    geometry = torch.as_tensor(geometry, device=memory.device, dtype=torch.float32)
    wrist = memory.reshape(2, 14, 2, 14, 2048)[0, :, 1].reshape(196, 2048).float()
    reduced = F.layer_norm(wrist, (2048,)) @ projection
    visual = F.normalize(reduced - reduced.mean(dim=0, keepdim=True), dim=-1)
    grid = torch.as_tensor(GRID - .5, device=memory.device, dtype=torch.float32)
    design = torch.cat((visual, visual * grid[:, :1], visual * grid[:, 1:]), dim=-1)
    mean, std, bias, coefficients = [torch.as_tensor(v, device=memory.device, dtype=torch.float32)
                                     for v in (mean, std, bias, coefficients)]
    return geometry + (bias + ((design - mean) / std) @ coefficients)[:, 0]


def auxiliary(memory, proprio, row, projection, fitted):
    import torch

    weight = label_density([row])[0, 1]
    target = torch.as_tensor(weight / weight.sum(), device=memory.device, dtype=torch.float32)
    logits = LOGIT_SCALE * scores(memory, proprio, projection, fitted)
    return -(target * logits.log_softmax(dim=0)).sum()


def tests():
    import torch

    rng = np.random.default_rng(183)
    p = np.zeros(8, dtype=np.float32)
    w = torch.tensor(rng.normal(size=(2048, 6)).astype(np.float32)) / np.sqrt(6.)
    memory = torch.tensor(rng.normal(size=(1, 784, 2048)).astype(np.float32), requires_grad=True)
    geom = (np.zeros(14), np.ones(14), np.zeros(196), np.zeros((14, 196)))
    residual = (np.zeros(18), np.ones(18), np.zeros(1), rng.normal(size=(18, 1)))
    row = dict(centers=[[[111., 95.], [15., 51.]], [[223., 133.], [96., 122.]]])
    loss = auxiliary(memory, p, row, w, (geom, residual))
    loss.backward()
    direct_wrist(memory.grad)
    assert loss.isfinite() and loss > 0
    alternative = dict(centers=[[[0., 0.], r[1]] for r in row['centers']])
    assert torch.equal(loss, auxiliary(memory, p, alternative, w, (geom, residual)))
    return True

def fitted_readout(path, tasks):
    with np.load(path, allow_pickle=False) as archive:
        return {task: tuple(tuple(archive[f'{task}_{name}_{i}'] for i in range(4)) for name in ('prior', 'residual'))
                for task in tasks}

if __name__ == "__main__":
    if tests():
        print("Passed: direct gradient on current wrist patches only.")
