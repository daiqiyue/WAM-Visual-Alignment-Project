"""Causal gating and a common horizontal edit of a single native action packet."""

from dataclasses import dataclass

import numpy as np


ARMS = ("native", "coordinate", "margin")
STRIDE = 8
THRESHOLD = 0.5
MAX_RESIDUAL = 0.4


@dataclass
class FirstOpening:
    """Track the first release-like opening from gripper commands actually sent."""

    closing_run: int = 0
    consumed: bool = False

    def candidate(self, gripper):
        if self.consumed:
            return None
        opening = np.flatnonzero(np.asarray(gripper) < 0)
        if not len(opening):
            return None
        offset = int(opening[0])
        return offset if self.closing_run + offset >= STRIDE else None

    def execute(self, gripper):
        assert gripper in (-1, 1)
        if gripper > 0:
            self.closing_run += 1
        else:
            self.consumed |= self.closing_run >= STRIDE
            self.closing_run = 0


def action_packet(raw):
    original = np.array(raw, copy=True)
    assert original.shape == (STRIDE, 7) and np.isfinite(original).all()
    original[:, 6] = np.where(original[:, 6] < 0.5, 1, -1)
    return original


def packet_edits(original, opening, current_xy, center, radius, motion_m_per_unit, scores):
    """Project predicted release alignment into the training placement region."""
    center = np.asarray(center)
    current_xy = np.asarray(current_xy)
    assert center.shape == current_xy.shape == (2,) and np.isfinite(center).all() and np.isfinite(current_xy).all()
    assert 0 <= opening < STRIDE and original[opening, 6] == -1 and (original[:opening, 6] == 1).all()
    assert motion_m_per_unit > 0 and radius > 0
    assert set(scores) == {"coordinate", "margin"} and all(0 <= prob <= 1 for prob in scores.values())
    base_xy = np.clip(original[:opening, :2], -1.0, 1.0)
    forecast = current_xy + motion_m_per_unit * base_xy.sum(axis=0)
    towards = center - forecast
    distance = float(np.linalg.norm(towards))
    shift = towards * (1 - radius / distance) if distance > radius else np.zeros(2)
    delta = np.zeros(2)
    if opening:
        delta = shift / (opening * motion_m_per_unit)
        magnitude = np.linalg.norm(delta)
        if magnitude > MAX_RESIDUAL:
            delta *= MAX_RESIDUAL / magnitude
    edited = original.copy()
    if np.any(delta):
        proposed = np.clip(base_xy + delta, -1.0, 1.0)
        changed = np.any(proposed != base_xy, axis=1)
        edited[:opening, :2][changed] = proposed[changed]
    options = {"native": original, **{arm: edited if score < THRESHOLD else original for arm, score in scores.items()}}
    audit = dict(native_forecast_xy_m=forecast.tolist(), region_shift_xy_m=shift.tolist(),
                 requested_per_command=delta.tolist(), scores=scores,
                 actual_command_delta={arm: (np.clip(option[:opening, :2], -1, 1) - base_xy).tolist()
                                       for arm, option in options.items()})
    return options, audit
