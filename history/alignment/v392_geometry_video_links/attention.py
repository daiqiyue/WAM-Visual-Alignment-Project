"""Soft video links between current patches compatible with the calibrated viewing rays."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import ROOT
from v293_cross_view_target_agreement import screen as stereo
from v390_directional_camera_attention import attention as parent


ARM = 'calibrated_video_links'
BLOCKS = parent.BLOCKS
FRACTIONS = (.25, .5, 1.)
CALIBRATION = stereo.camera.CALIBRATION
PLANES = stereo.PLANES
DATASET = ROOT / 'dataset_split_v3.json'
AXES = stereo.camera.AXES
HEIGHTS = np.asarray(stereo.HEIGHTS)
GRID = 14
SUBCELLS = 2
SIGMA = .65
SHIFT = (5, 7)
NEIGHBORS = np.array([(x, y) for x in range(-2, 3) for y in range(-2, 3)])


@lru_cache(maxsize=1)
def rigs():
    read = stereo.read
    registration, planes, dataset = map(read, (CALIBRATION, PLANES, DATASET))
    assert not registration['used_Plus'] and registration['used_original_clean_proprio_only']
    assert planes['original_clean_only'] and read(AXES)['signs'] == [-1, -1]
    assert registration['rollouts'] == registration['model_updates'] == planes['policy_updates'] == 0
    tasks = {row['instruction']: row['task_index'] for row in dataset['episodes'] if row['split'] == 'train'}
    assert len(tasks) == 10 and set(tasks.values()) == set(range(10))
    return {text: (registration['camera_calibration'][text]['geometry'],
                   planes['training_plane_medians'][str(task)]['world_z']) for text, task in tasks.items()}


def patch_id(cells):
    return cells[..., 1] * GRID + cells[..., 0]


def geometry(pose, rig, height):
    """Sample the original clean-defined workspace depths for each external patch."""
    assert pose.shape == (6,) and np.isfinite(pose).all()
    _, (external, wrist) = stereo.hypotheses(pose, rig, height, HEIGHTS, GRID * SUBCELLS)
    result = np.zeros((GRID**2, GRID**2), dtype=np.float32)
    if len(external) == 0:
        return result
    source = patch_id(np.floor(external * GRID).astype(int))
    cell = wrist * GRID - .5
    near = np.rint(cell).astype(int)[:, None, :] + NEIGHBORS[None, :, :]
    distance = ((near - cell[:, None, :])**2).sum(-1)
    visible = ((near >= 0) & (near < GRID)).all(-1) & (distance <= (3 * SIGMA)**2)
    weights = np.exp(-distance / (2 * SIGMA**2)).astype(np.float32)
    np.maximum.at(result, (np.broadcast_to(source[:, None], visible.shape)[visible], patch_id(near)[visible]), weights[visible])
    return result


def shifted(matrix):
    """Spatially wrong control with the same number and weights of links."""
    rolled = np.roll(matrix.reshape(GRID**2, GRID, GRID), SHIFT, axis=(1, 2))
    return rolled.reshape(matrix.shape)


def build_bias(weights, strength, device, dtype):
    positions = torch.arange(784, device=device).reshape(2, GRID, 2, GRID)
    left, right = (positions[0, :, cam, :].flatten() for cam in (0, 1))
    odds = torch.log1p(strength * torch.as_tensor(weights, device=device)).to(dtype)
    bias = torch.zeros((784, 784), device=device, dtype=dtype)
    bias[left[:, None], right[None, :]] = odds
    bias[right[:, None], left[None, :]] = odds.T
    queries = torch.where(bias.any(1))[0]
    return queries, bias[None, None]


@contextmanager
def attenuate(transformer, current, strength, trace=None, wrong_partner=False):
    rig = rigs().get(current.instruction) if strength else None
    if rig is None:
        yield
        return
    weights = geometry(np.asarray(current.proprio[:6], dtype=np.float64), *rig)
    if not weights.any():
        yield
        return
    if wrong_partner:
        weights = shifted(weights)
    def bias(query, key, fraction, dtype):
        return build_bias(weights, fraction, query.device, dtype)[1]

    def layout(device):
        # Compute the active query rows from the frozen geometric support, independently of dtype.
        rows = np.where(np.concatenate((weights.any(1), weights.any(0))).reshape(2, GRID, GRID).transpose(1, 0, 2).ravel())[0]
        return torch.as_tensor(rows, device=device), None

    with patch.multiple(parent, layout=layout, bias_from_layout=bias, FRACTIONS=FRACTIONS):
        with parent.attenuate(transformer, strength, trace):
            yield


def fixture():
    origin = np.array([0., 0., 1.])
    identity = np.eye(3)
    rig = dict(external=dict(world_xyz=origin, world_rotation=identity, fovy=75.),
               wrist=dict(hand_to_camera_rotation=identity, grip_to_camera_in_hand=np.zeros(3), fovy=75.))
    result = geometry(np.r_[origin, 0., 0., 0.], rig, .5)
    assert result.shape == (196, 196) and np.all(result.diagonal() > .85)
    assert np.count_nonzero(result) == np.count_nonzero(shifted(result))
    assert np.array_equal(np.sort(result.ravel()), np.sort(shifted(result).ravel()))
    assert np.max(shifted(result).diagonal()) == 0.
    query, bias = build_bias(result, 1., 'cpu', torch.float32)
    assert query.tolist() == list(range(392)) and not torch.any(bias[..., 392:, :]) and not torch.any(bias[..., :, 392:])
    assert torch.equal(bias.transpose(-1, -2), bias)
    tokens = torch.arange(392).reshape(14, 2, 14)
    for camera in (0, 1):
        selected = tokens[:, camera, :].flatten()
        assert not torch.any(bias[0, 0, selected[:, None], selected[None, :]])
