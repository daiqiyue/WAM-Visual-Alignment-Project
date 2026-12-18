"""Propagate calibrated position variance through the existing planar warp."""
import numpy as np

from .selection import rankings

ARMS = ('start_risk', 'grasp_risk')


def transfer_variance(sample_pose, anchors, trace, role):
    dist_sq = np.square(sample_pose[:, None, :2] - anchors[None, :, :2]).sum(-1)
    weight = (dist_sq + .01**2)**-1.5
    weight /= weight.sum(1, keepdims=True)
    weight[:, role+1] -= 1
    return float((np.square(weight) @ trace).mean())


def rank_with_risk(library, annotations, hand, points, covariance_trace):
    chosen, rows = rankings(library, annotations, hand, points)
    trace = np.r_[0., covariance_trace]
    assert len(trace) == len(points)+1 and np.isfinite(trace).all() and (trace >= 0).all()
    for donor, row in zip(library, rows):
        pose = donor['pose']
        anchors = np.vstack([pose[0, :3], donor['points']])
        phases = annotations[donor['e']]
        for arm, base in zip(ARMS, ('start_penalty', 'grasp_penalty')):
            values = [transfer_variance(pose[slots] if arm=='grasp_risk' else pose[:1], anchors, trace, role)
                      for role, slots in phases.items()]
            row['scores'][arm] = row['scores'][base] + float(np.mean(values))
            row[arm+'_variance'] = float(np.mean(values))
    chosen.update({a: min(rows, key=lambda r: r['scores'][a])['donor'] for a in ARMS})
    return chosen, rows
