"""Fixed, low-dimensional scene-by-command terms for clean object response."""

import numpy as np


VISUAL_DIM = 128
FACTORS = 12
RIDGE = .02


def latent(x, query, seed):
    x = np.asarray(x, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    mean, sigma = x.mean(axis=0), np.maximum(x.std(axis=0), .01)
    transform = np.random.default_rng(seed).normal(size=(x.shape[1], FACTORS)) / x.shape[1]**.5
    return tuple(np.tanh((values - mean) @ (transform / sigma[:, None])) for values in (x, query))


def compact_commands(blocks):
    assert blocks.ndim == 3 and blocks.shape[1:] == (8, 7)
    early = blocks[:, :4].mean(axis=1)
    late = blocks[:, 4:].mean(axis=1)
    # The recorded command convention is preserved. Keep direction and grip separately.
    return np.column_stack((early, late, late - early))


def interaction(left, right):
    return (left[:, :, None] * right[:, None, :]).reshape(len(left), -1)


def designs(train, test, train_commands, test_commands, *, use_visual, interaction_source=None):
    t, h = compact_commands(train_commands), compact_commands(test_commands)
    x, y = [train['state'], t], [test['state'], h]
    if use_visual:
        assert train['visual'].shape[1] == test['visual'].shape[1] == VISUAL_DIM
        x.append(train['visual'])
        y.append(test['visual'])
    if interaction_source is not None:
        q, r = latent(train[interaction_source], test[interaction_source], 19701)
        a, b = latent(t, h, 19702)
        x.append(interaction(q, a))
        y.append(interaction(r, b))
    return np.column_stack(x), np.column_stack(y)


def fit_response(features, targets, episode):
    weights = np.array([1 / np.count_nonzero(episode == key) for key in episode])
    weights /= weights.sum()
    mean = weights @ features
    std = np.sqrt(weights @ np.square(features - mean))
    scale = np.maximum(std, .01)
    x = np.column_stack((np.ones(len(features)), (features - mean) / scale))
    w = x * weights[:, None]
    penalty = RIDGE * np.eye(x.shape[1])
    penalty[0, 0] = 0
    coefficient = np.linalg.solve(x.T @ w + penalty, w.T @ targets)
    return mean, scale, coefficient


def predict(fit, features):
    mean, scale, coefficient = fit
    return np.column_stack((np.ones(len(features)), (features - mean) / scale)) @ coefficient


def self_test():
    rng = np.random.default_rng(19703)
    count = 1024
    state = np.zeros((count, 3))
    visual = np.zeros((count, VISUAL_DIM))
    visual[:, 0] = rng.choice((-1., 1.), count)
    commands = np.zeros((count, 8, 7))
    commands[:, :, 0] = rng.choice((-1., 1.), count)[:, None]
    truth = np.c_[visual[:, 0] * commands[:, 0, 0], np.zeros((count, 2))]
    fields = ('state', 'visual')
    t = dict(zip(fields, (state[:768], visual[:768]), strict=True))
    h = dict(zip(fields, (state[768:], visual[768:]), strict=True))
    errors = {}
    for name, cross in [('additive', None), ('conditional', 'visual')]:
        x, q = designs(t, h, commands[:768], commands[768:], use_visual=True, interaction_source=cross)
        fit = fit_response(x, truth[:768], np.arange(768))
        errors[name] = np.linalg.norm(predict(fit, q) - truth[768:], axis=1).mean()
    assert errors['conditional'] < .15 and errors['additive'] > .8, errors
    return True
