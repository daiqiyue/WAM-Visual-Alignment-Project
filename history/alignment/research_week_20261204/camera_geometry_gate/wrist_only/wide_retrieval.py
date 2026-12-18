"""Expose widened wrist logits through the existing retrieval controller."""

from unittest.mock import patch

import numpy as np
import torch

from .. import camera_closedloop as camera
from .width import normalize_widths


def project_readout(rows, width):
    """Preserve every landmark logit using one controller channel per moving landmark."""
    projection = np.zeros((width, 32))
    projected = []
    channel = 0
    for row in rows:
        item = {key: row[key] for key in ('name', 'fixed', 'mean')}
        if not row['fixed']:
            head = row[str(width)]
            scales, weights = np.asarray(head['scale']), np.asarray(head['weights'])
            assert scales.shape == weights.shape == (width,) and (scales > 0).all() and channel < 32
            assert np.isfinite(scales).all() and np.isfinite(weights).all()
            projection[:, channel] = weights / scales
            selection_weights = [0.] * 64
            selection_weights[32 + channel] = 1.
            item.update(points=row['points'], prior=row['prior'], dino=dict(scale=[1.] * 64, weights=selection_weights))
            channel += 1
        projected.append(item)
    return projected, projection


class WideWristPolicy(camera.GeometryPolicy):
    def __init__(self, base, width, coefficients, projections):
        super().__init__(base.ext, coefficients, base.cal, base.bank, base.names)
        self.arm = base.arm
        self.width = width
        self.projections = {task: torch.as_tensor(matrix, dtype=self.ext.dino_out.dtype,
                                                   device=self.ext.dino_out.device) for task, matrix in projections.items()}

    def action(self, current, seed):
        if self.calls:
            return super().action(current, seed)
        projection = self.projections[str(self.names[current.instruction])]
        if self.width == 64:
            with patch.object(self.ext, 'dino_out', projection):
                return super().action(current, seed)
        assert self.width == 768
        native_grid, original_out = camera.runner.old.teacher_grid, self.ext.dino_out

        def project_wide(model, observation, first):
            identity = torch.eye(768, device=first.device, dtype=first.dtype)
            joined = native_grid(model, observation, torch.cat((first, identity), dim=1))
            return normalize_widths(joined, original_out)[2] @ projection

        identity = torch.eye(32, device=projection.device, dtype=projection.dtype)
        with patch.object(camera.runner.old, 'teacher_grid', project_wide), patch.object(self.ext, 'dino_out', identity):
            return super().action(current, seed)
