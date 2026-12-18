"""Score matched two-camera evidence that a goal lies beyond its control grid."""

import numpy as np

from research_week_20261204.local_grasp_likelihood.geometry import project, sample_grid


CAMERAS = ('external', 'wrist')
METHODS = ('two_view', 'external')
AXIS = np.arange(-9,10)
SIDE = np.stack(np.meshgrid(AXIS,AXIS),axis=-1).reshape(-1,2)
OUTSIDE = np.max(np.abs(SIDE),axis=1)>4
OFFSETS = np.column_stack((.01*SIDE,np.zeros(len(SIDE))))


def margins(logits, visible):
    inside = visible & ~OUTSIDE
    if not np.any(inside):
        return None
    return np.where(visible & OUTSIDE,logits-np.max(logits[inside]),-np.inf)


def summarize(proposals):
    reduced = {}
    for method in METHODS:
        valid = [r[method] for r in proposals if r[method] is not None]
        reduced[method] = max(valid,key=lambda x:x['score']) if valid else None
    return reduced


def score(grid, pose, cameras, models):
    assert grid.shape==(2,14,14,32) and pose.shape==(8,)
    proposals = []
    for item in models:
        if item['fixed']:
            continue
        original = np.asarray(item['points'])
        np.testing.assert_allclose(np.ptp(original,axis=0),[.08,.08,0],rtol=0,atol=1e-8)
        center = original[40]
        points = center+OFFSETS
        coefficients = np.asarray(item['dino']['weights'])/np.asarray(item['dino']['scale'])
        assert coefficients.shape==(64,)
        view_scores = []
        for index, camera in enumerate(CAMERAS):
            uv, visible = project(points,pose,cameras,camera)
            feature = sample_grid(grid[index],uv,visible)
            start = index*32
            view_scores.append(margins(feature@coefficients[start:start+32],visible))
        external, wrist = view_scores
        combined = np.minimum(external,wrist) if external is not None and wrist is not None else None
        summary = {}
        for method, array in zip(METHODS,(combined,external),strict=True):
            if array is None or not np.isfinite(array).any():
                summary[method] = None
            else:
                index = int(np.argmax(array))
                summary[method] = dict(score=float(array[index]),goal=item['name'],
                                       xyz=points[index].tolist(),offset_cm=SIDE[index].tolist())
        proposals.append(summary)
    return summarize(proposals)
