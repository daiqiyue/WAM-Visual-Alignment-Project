"""Estimate clearance once per existing action packet and never delay release."""

import numpy as np


PACKET = 8
MAX_UP = .25
ARMS = ('base', 'lift', 'clearance')


def retreat(packet, hand, receiver, reference):
    """Return lift-only and receiver-aware action packets with one common lift."""
    assert packet.shape == (PACKET, 7) and np.all(packet[:, 6] == 1)
    offset = np.asarray(hand[:3]) - receiver
    distance = float(np.linalg.norm(offset[:2]))
    height = float(offset[2])
    radius, target, scale = (reference[key] for key in ('radius_m', 'end_height_m', 'meters_per_up_command'))
    if distance > radius or height >= target:
        return packet, packet, None

    need = target - height - scale * float(packet[:, 2].sum())
    up = float(np.clip(need / (scale * PACKET), 0., MAX_UP))
    lift = packet.copy()
    lift[:, 2] = np.minimum(1., lift[:, 2] + up)
    clearance = lift.copy()
    if distance > 1e-6:
        outward = offset[:2] / distance
        predicted_height = height + scale * np.r_[0., np.cumsum(lift[:-1, 2])]
        inward = np.minimum(clearance[:, :2] @ outward, 0.)
        below = predicted_height < target
        clearance[:, :2] = np.clip(clearance[:, :2] - (below * inward)[:, None] * outward, -1., 1.)
    record = dict(start_radius_m=distance, start_height_m=height, end_height_reference_m=target,
                  added_up_command=up, changed_lift_rows=int(np.any(lift != packet, axis=1).sum()),
                  changed_planar_rows=int(np.any(clearance[:, :2] != packet[:, :2], axis=1).sum()))
    return lift, clearance, record


def fixture():
    part = np.tile(np.array([-.4, .2, .2, -.3, .1, .5, 1.]), (PACKET, 1))
    reference = dict(radius_m=.08, end_height_m=.12, meters_per_up_command=.012)
    hand, receiver = np.array([.04, 0., .09]), np.zeros(3)
    lift, guarded, record = retreat(part, hand, receiver, reference)
    np.testing.assert_array_equal(lift[:, :2], part[:, :2])
    np.testing.assert_array_equal(guarded[:, 1:], lift[:, 1:])
    np.testing.assert_array_equal(part[:, 3:], guarded[:, 3:])
    assert record['changed_lift_rows'] == record['changed_planar_rows'] == PACKET
    assert np.all(guarded[:, 0] == 0.) and np.all(guarded[:, 2] > part[:, 2])
    moved = part.copy()
    moved[:, 0] *= -1
    plain, guarded, _ = retreat(moved, hand, receiver, reference)
    np.testing.assert_array_equal(plain, guarded)
    at_clearance, _, inactive = retreat(part, hand + [0., 0., .04], receiver, reference)
    assert inactive is None and at_clearance is part
