"""A current-observation, budgeted approach and placement fragment."""

from dataclasses import dataclass

import numpy as np

from ..residual_goal_readout.entry import aligned_pose, approach_waypoints, MIN_ENTRY
from ..residual_goal_readout.oracle import STEP_LIMIT, choose
from ..scene_registered_demo.run import displacement
from ..scene_visual.commands import commands

PACKET = 8


@dataclass
class Approach:
    donor: dict
    points: np.ndarray
    start: int
    wrist: np.ndarray

    def __post_init__(self):
        self.limit = STEP_LIMIT - len(self.donor["cmd"])
        assert self.limit - self.start >= MIN_ENTRY
        self.waypoints = approach_waypoints(self.wrist, self.donor, self.points[0]-self.donor["points"][0])
        self.waypoint = 0
        self.fragment = None
        self.entry_step = None
        self.done = False

    def packet(self, wrist, step, native):
        if self.done:
            return None, "ended"
        if self.fragment is None:
            while self.waypoint < len(self.waypoints):
                delta, rotate = aligned_pose(wrist, self.waypoints[self.waypoint])
                if np.linalg.norm(delta) > .012 or np.linalg.norm(rotate) > .14:
                    break
                self.waypoint += 1
            if self.waypoint < len(self.waypoints):
                if step + PACKET > self.limit:
                    self.done = True
                    return None, "entry_timeout"
                delta, rotate = aligned_pose(wrist, self.waypoints[self.waypoint])
                command = np.r_[np.clip(.25*np.r_[delta/.05, rotate/.5], -.4, .4), 1.]
                return np.repeat(command[None], PACKET, axis=0), "approach"
            assert step <= self.limit
            path = self.donor["pose"][:, :3]
            self.fragment = displacement(path, np.vstack([path[0], self.donor["points"]]),
                                         np.vstack([wrist[:3], self.points]))
            self.entry_step = step
        k = step - self.entry_step
        if k >= len(self.donor["cmd"]):
            self.done = True
            return None, "fragment_complete"
        value = commands(self.donor, self.fragment, wrist, k)
        if len(value) == PACKET:
            return value.astype(np.float64), "fragment"
        full = native().copy()
        full[:len(value)] = value
        return full, "fragment_mixed"


def pick(probabilities, scene, wrist, library, step):
    if not any(p >= .5 for p in probabilities.values()):
        return None
    for name, p in probabilities.items():
        goal = tuple(name.split("/"))
        if p >= .5 or goal not in library:
            continue
        points = np.stack([scene[k] for k in goal[1:]])
        donor = choose(library[goal], wrist, points, STEP_LIMIT-step-MIN_ENTRY)
        if donor is not None:
            return goal, Approach(donor, points, step, wrist)
    return None
