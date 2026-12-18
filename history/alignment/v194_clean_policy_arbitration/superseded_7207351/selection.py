"""Select an intact policy proposal using scores fitted to original clean actions."""

import numpy as np


ARMS = ('native', 'wrist', 'motion')
RIDGE = 2.0


def errors(blocks, target, mask):
    assert blocks.shape == (len(target), len(ARMS), 2, 8, 7)
    assert target.shape == mask.shape == (len(target), 8, 6)
    absolute = np.abs(blocks[:, :, 0, :, :6] - target[:, None])
    valid = mask[:, None].astype(bool)
    assert valid[:, :, :4].any(axis=(1, 2, 3)).all()
    full = (absolute * valid).sum(axis=(2, 3)) / valid.sum(axis=(2, 3))
    early = (absolute[:, :, :4] * valid[:, :, :4]).sum(axis=(2, 3)) / valid[:, :, :4].sum(axis=(2, 3))
    return full, early


def eligible(blocks):
    grip = blocks[:, :, 0, :, 6]
    return (grip == grip[:, :1]).all(axis=-1)


def features(blocks, state, task, frame):
    # Error is used as a fitting target only. All predictors exist before action execution.
    proposal = blocks[:, :, 0, :, :6]
    translation = slice(0, 3)
    rotation = slice(3, 6)
    pieces = [np.eye(10)[task], np.log1p(frame)[:, None], np.sin(state), np.cos(state)]
    for change in (proposal, proposal - proposal[:, :1], proposal - blocks[:, :, 1, :, :6]):
        pieces.extend(np.abs(change[:, :, :, axes]).mean(axis=(2, 3)) for axes in (translation, rotation))
        pieces.extend(np.abs(change[:, :, :4, axes]).mean(axis=(2, 3)) for axes in (translation, rotation))
    pieces.append((blocks[:, :, 0, :, 6] != blocks[:, :, 1, :, 6]).mean(axis=2))
    matrix = np.column_stack(pieces)
    assert np.isfinite(matrix).all()
    return matrix


def fit(x, outcomes, allowed):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .001)
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    coefficients = []
    for arm in range(1, len(ARMS)):
        use = allowed[:, arm]
        assert use.sum() > design.shape[1]
        a = design[use]
        improvement = outcomes[use, 0] - outcomes[use, arm]
        penalty = RIDGE * np.eye(a.shape[1]); penalty[0, 0] = 0
        coefficients.append(np.linalg.solve(a.T @ a + penalty, a.T @ improvement))
    return dict(mean=mean.tolist(), scale=scale.tolist(), coefficients=np.stack(coefficients, axis=1).tolist())


def predict(x, allowed, fitted):
    standardized = (x - fitted['mean']) / fitted['scale']
    gain = np.column_stack((np.zeros(len(x)), np.column_stack((np.ones(len(x)), standardized)) @ fitted['coefficients']))
    return np.argmax(np.where(allowed, gain, -np.inf), axis=1)


def medoid(blocks, allowed):
    proposal = blocks[:, :, 0]
    distances = np.abs(proposal[:, :, None, :, :6] - proposal[:, None, :, :, :6]).mean(axis=(3, 4))
    cost = (distances * allowed[:, None]).sum(axis=2)
    return np.argmin(np.where(allowed, cost, np.inf), axis=1)
