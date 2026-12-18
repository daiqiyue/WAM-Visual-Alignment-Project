import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from scipy.spatial.transform import Rotation
from research_week_20261204.scene_visual.vision import features
from research_week_20261204.local_grasp_likelihood.geometry import predict


def posterior(grid, pose, cameras, model):
    p, directions = [], []
    for item in model:
        center = np.asarray(item['mean'])
        expected, shift = center.copy(), np.zeros((2, 3))
        if not item['fixed']:
            points = np.asarray(item['points'])
            probs = predict(features(grid, pose, cameras, points), np.array(item['prior']), item['dino'])
            expected = probs @ points
            sharpened = (probs**2 / (probs @ probs)) @ points
            shift[:, :2] = [expected[:2] - center[:2], sharpened[:2] - expected[:2]]
        p.append(expected)
        directions.append(shift)
    return np.array(p), np.array(directions)


def adjust(point, shift, params):
    return point + np.einsum('rkd,k->rd', shift, params)


def example(point, shift, teacher, hand, donors):
    relative = np.stack([d['points'] - d['pose'][0, :3] for d in donors])
    orientation = Rotation.from_rotvec(hand[3:6]) * Rotation.from_rotvec(
        np.stack([d['pose'][0, 3:6] for d in donors])).inv()
    rotation_cost = (.1 * orientation.magnitude())**2
    def dist(x):
        return np.sum((x - hand[:3] - relative)**2, axis=-1).mean(1) + rotation_cost
    target = dist(teacher)
    ordered = np.sort(target)
    tau = max(ordered[2] - ordered[0], .0025**2)
    # The squared correction term is constant across donors and cancels in the softmax.
    slope = 2 * np.einsum('nrd,rkd->nk', point - hand[:3] - relative, shift) / len(point)
    return -dist(point)/tau, -slope/tau, softmax(-target/tau)


def train_rank(examples):
    def loss(params):
        total, grad = 0., np.zeros(2)
        for base, slope, target in examples:
            logits = base + slope @ params
            total += logsumexp(logits) - logits @ target
            grad += (softmax(logits) - target) @ slope
        return total/len(examples) + .01 * (params @ params), grad/len(examples) + .02*params
    result = minimize(loss, np.zeros(2), jac=True, method='L-BFGS-B', bounds=[(-1.5, 2)]*2,
                      options={'ftol':1e-13, 'gtol':1e-9})
    assert result.success, result.message
    return dict(params=result.x.tolist(), initial_loss=loss(np.zeros(2))[0], final_loss=result.fun,
                rows=len(examples), iterations=int(result.nit))
