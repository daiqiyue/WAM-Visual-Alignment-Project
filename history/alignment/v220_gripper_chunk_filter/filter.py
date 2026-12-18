"""Remove brief reversals only when the action plan already contains a return."""

import numpy as np


CHUNK = 8
MAX_PULSE = 3


def filter_chunk(actions, previous=None):
    assert actions.ndim == 2 and actions.shape[1] == 7 and 1 <= len(actions) <= CHUNK
    gripper = actions[:, 6]
    assert np.isin(gripper, (0, 1, -1)).all()
    assert previous is None or previous in (0, 1, -1)
    boundaries = [0, *(np.flatnonzero(gripper[1:] != gripper[:-1]) + 1), len(gripper)]
    output = actions.copy()
    stable = gripper[0] if previous is None else previous
    for first, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        value = gripper[first]
        returns = stop < len(gripper) and gripper[stop] == stable
        if value != stable and returns and stop-first <= MAX_PULSE:
            output[first:stop, 6] = stable
        else:
            stable = value
    return output


def on_recording(actions):
    output = actions.copy()
    previous = None
    for start in range(0, len(actions), CHUNK):
        correction = filter_chunk(actions[start:start+CHUNK], previous)
        output[start:start+CHUNK] = correction
        previous = correction[-1, 6]
    return output
