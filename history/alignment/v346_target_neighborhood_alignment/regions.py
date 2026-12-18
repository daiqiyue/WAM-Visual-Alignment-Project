"""Matched target-neighborhood and displaced losses on original clean frames."""

import numpy as np
import torch
from torch.nn import functional as F

from v114_dino_spatial_relation.objective import camera_time_groups
from v331_current_spatial_edges.objective import OFFSETS, profiles


def weights(coverage):
    assert coverage.shape == (2, 14, 14) and coverage.dtype == np.uint16
    cells = coverage.astype(np.float32) / 65535
    padded = np.pad(cells, ((0, 0), (1, 1), (1, 1)))
    neighborhood = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(-2, -1)).max(axis=(-2, -1))
    masks = []
    for distance in OFFSETS:
        masks.extend((
            np.maximum(neighborhood[:, distance:, :], neighborhood[:, :-distance, :]),
            np.maximum(neighborhood[:, :, distance:], neighborhood[:, :, :-distance]),
        ))
    displaced = []
    for target in masks:
        _, height, width = target.shape
        shifts = ((height // 2, 0), (0, width // 2), (height // 2, width // 2),
                  (height // 2, -width // 2))
        alternatives = [np.roll(target, shift, axis=(-2, -1)) for shift in shifts]
        displaced.append(np.stack([
            min((candidate[view] for candidate in alternatives),
                key=lambda other: float(np.minimum(other, target[view]).sum()))
            for view in range(2)
        ]))
        assert np.array_equal(np.sort(target.reshape(2, -1)), np.sort(displaced[-1].reshape(2, -1)))
    return tuple(masks), tuple(displaced)


def support(regions):
    focus, displaced = regions
    mass = sum(x.sum(axis=(-2, -1)) for x in focus)
    intersection = sum(np.minimum(a, b).sum(axis=(-2, -1)) for a, b in zip(focus, displaced, strict=True))
    return mass, np.divide(intersection, mass, out=np.zeros_like(mass), where=mass > 0)


def losses(memories, teacher, regions):
    assert len(memories) == 8 and all(m.shape == (1, 784, 2048) for m in memories)
    grid = camera_time_groups(torch.cat(memories), 14)[:, 0].reshape(8, 2, 14, 14, 2048)
    errors = [
        F.smooth_l1_loss(local, target.detach().expand_as(local), reduction="none")
        for local, target in zip(profiles(grid), teacher, strict=True)
    ]
    outputs = []
    for region in regions:
        by_offset = []
        for error, mask in zip(errors, region, strict=True):
            weight = torch.as_tensor(mask, device=error.device)
            assert weight.shape == error.shape[1:]
            assert (weight.sum(dim=(-2, -1)) > 0).all()
            by_offset.append((error * weight).sum(dim=(-2, -1)) / weight.sum(dim=(-2, -1)))
        outputs.append(torch.stack(by_offset).mean(dim=(0, 1)))
    return tuple(outputs)
