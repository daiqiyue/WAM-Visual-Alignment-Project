"""Observational grasp monitor, shared by shadow replay and the actor."""

from ..acquisition_release import detector as acquisition
from .calibrate import PACKET, aperture, window


class Monitor:
    def __init__(self, donor, floor, model):
        self.timing = window(donor["cmd"])
        self.floor = floor
        self.model = model
        self.poses = []
        self.acquired = False
        self.certificate = None

    def observe(self, index, pose):
        if self.timing is None or self.floor is None or self.certificate is not None:
            return False
        close,check,_ = self.timing
        if index>check:
            return False
        assert index == PACKET*len(self.poses)
        self.poses.append(pose.copy())
        score = acquisition.probability(self.model, acquisition.features(self.poses)) if index>close else None
        if score is not None:
            self.acquired |= score >= self.model["settings"]["observed"]
        if index != check:
            return False
        decision = aperture(pose)<self.floor and not self.acquired
        self.certificate=dict(index=index,close=close,aperture_m=aperture(pose), floor_m=self.floor,
                              acquisition_score=score, declared=self.acquired, early_return=decision)
        return decision
