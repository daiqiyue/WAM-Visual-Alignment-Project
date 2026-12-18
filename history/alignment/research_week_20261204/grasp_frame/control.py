"""Transform a clean hand trajectory using the rigid object frame."""

import numpy as np
from scipy.spatial.transform import Rotation


PACKET = 8
APPROACH_STEPS = 16
LIFT_STEPS = 16


def limits(close, contact, reopen):
    first = max(0, close // PACKET * PACKET - APPROACH_STEPS)
    end = min(reopen // PACKET * PACKET, (contact + LIFT_STEPS + PACKET - 1) // PACKET * PACKET)
    assert first < close < end <= reopen
    return first, end


def object_reference(poses, source_position, source_rotation, position, rotation, match_rotation):
    """Anchors are body origins. Each rotation maps local axes into world axes."""
    transform = rotation * source_rotation.inv() if match_rotation else Rotation.identity()
    desired_position = position + transform.apply(poses[:, :3] - source_position)
    desired_rotation = (transform * Rotation.from_rotvec(poses[:, 3:6])).as_rotvec()
    return np.c_[desired_position, desired_rotation]


def correction(reference, observed):
    """The published router's proportional pose correction and saturation."""
    rotation = Rotation.from_rotvec(reference[3:6]) * Rotation.from_rotvec(observed[3:6]).inv()
    return np.clip(.25 * np.r_[(reference[:3] - observed[:3]) / .05, rotation.as_rotvec() / .5], -.4, .4)


def commands(donor_commands, reference, observed, index):
    packet = donor_commands[index:index + PACKET].copy()
    packet[:, :6] = np.clip(packet[:, :6] + correction(reference[index], observed), -1, 1)
    return packet
