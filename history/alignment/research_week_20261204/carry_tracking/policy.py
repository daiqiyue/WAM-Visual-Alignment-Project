"""Make a donor wait at an eligible carry waypoint when wrist tracking lags."""
import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_visual.commands import commands
from .schedule import at_step, projected_lag


class CarryClock:
    def __init__(self, donor, shifts, windows, arm):
        self.donor = donor
        self.shifts = shifts
        self.reference = donor['pose'][:,:3]+shifts
        self.windows = windows
        self.arm = arm
        self.index = 0
        self.done = set()
        self.holds = []
        self.checks = []

    def packet(self, hand, physical_step):
        k = self.index
        if k >= len(self.donor['cmd']):
            return None
        w = at_step(self.windows,k)
        if w is not None and w['contact'] not in self.done:
            lag,limit = projected_lag(self.reference,hand,k)
            clock = dict(source_step=k,physical_step=physical_step,lag_cm=100*lag,limit_cm=100*limit,
                         target=w['target'],alarm=bool(lag>=limit))
            self.checks.append(clock)
            if self.arm=='timed_hold' or (self.arm=='lag_hold' and clock['alarm']):
                self.done.add(w['contact'])
                self.holds.append(clock)
                state = self.donor['pose'][k]
                orient = (Rotation.from_rotvec(state[3:6])*Rotation.from_rotvec(hand[3:6]).inv()).as_rotvec()
                delta = np.r_[(self.reference[k]-hand[:3])/.05,orient/.5]
                feedback = np.clip(.25*delta,-.4,.4)
                # Return normalized closed-gripper commands. The evaluator maps close to +1.
                return np.repeat(np.r_[feedback,0.][None],8,axis=0)
        packet = commands(self.donor,self.shifts,hand,k)
        self.index += len(packet)
        return packet
