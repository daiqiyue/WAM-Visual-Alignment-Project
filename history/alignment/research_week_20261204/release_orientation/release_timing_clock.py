"""Matched-budget release extension with observed horizontal and vertical feedback."""

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.placement_settle.control import norm_cap
from research_week_20261204.scene_visual.commands import commands


class ReleaseClock:
    def __init__(self,donor,reference,window,plate,recipe,mode,observe_truth=None):
        self.donor = donor
        self.reference = reference
        self.release,self.event = window
        self.plate = plate
        self.recipe = recipe
        self.guard = recipe['prefix_guard']
        self.mode = mode
        self.observe_truth = observe_truth
        assert mode in ('wait','sequence','truth')
        assert (mode=='truth') == (observe_truth is not None)
        assert self.donor['cmd'][self.release,6]<0
        self.block = int(recipe['action_packet'])
        self.delay = int(recipe['max_hold_steps'])
        assert self.block==8 and self.delay==24
        self.source = 0
        self.pending = 0
        self.inserted = None
        self.hold_steps = 0
        self.observations = []

    def estimated_mug(self,hand):
        offset = Rotation.from_rotvec(hand[3:6]).apply(self.event['object_in_hand'])
        return hand[:3]+offset

    def _feedback(self,hand,step):
        mug,plate = self.observe_truth() if self.observe_truth is not None else (self.estimated_mug(hand),self.plate)
        relative = mug-plate
        target = np.array(self.recipe['nominal_relative_m'])
        lateral = target[:2]-relative[:2]
        error = float(np.linalg.norm(lateral))
        aligned = error<=self.recipe['release_xy_p90_m']
        ready = aligned and relative[2]<=self.recipe['release_height_p90_m']
        z = target[2] if aligned else max(self.recipe['hover_height_m'],relative[2])
        action = np.zeros(7)
        if self.mode!='wait':
            delta = norm_cap(np.r_[lateral,z-relative[2]],.05)
            action[:3] = np.clip(.25*delta/.05,-.4,.4)
        self.observations.append(dict(physical_step=step,pending=self.pending,xy_error_m=error,
                                      relative_height_m=float(relative[2]),aligned=aligned,ready=bool(ready),
                                      phase='descend' if aligned else 'align',command=action.tolist()))
        return action

    def _prefix(self,hand,k):
        q = self.reference
        last = self.release//self.block*self.block
        clamp = False
        if self.inserted is None and last-16<=k<=last:
            offset = Rotation.from_rotvec(hand[3:6]).apply(self.event['object_in_hand'])
            lateral = (hand[:3]+offset-self.plate-self.event['object_to_plate'])[:2]
            clamp = np.linalg.norm(lateral)>self.guard['horizontal_m']
            if clamp:
                floor = self.plate[2]+self.guard['clearance_m']-offset[2]-self.donor['pose'][k,2]
                dz = float(np.clip(floor-self.reference[k,2],0.,.05))
                if dz>0:
                    q = self.reference.copy()
                    q[k,2] += dz
        packet = commands(self.donor,q,hand,k)
        if clamp:
            packet[:,2] = np.maximum(packet[:,2],0.)
        return packet

    def packet(self,hand,physical_step):
        if self.pending:
            length = min(self.pending,self.block)
            holding = np.repeat(self._feedback(hand,physical_step)[None],length,axis=0)
            self.hold_steps += length
            self.pending -= length
            if self.pending or length==self.block:
                return holding
            resume = commands(self.donor,self.reference,hand,self.source)[:self.block-length]
            self.source += len(resume)
            return np.concatenate([holding,resume])
        k = self.source
        if k>=len(self.donor['cmd']):
            return None
        value = self._prefix(hand,k)
        if self.inserted is None and k<=self.release<k+len(value):
            prefix = self.release-k
            idle = self.block-prefix
            self.inserted = physical_step+prefix
            self.pending = self.delay-idle
            self.hold_steps = idle
            self.source = self.release
            return np.concatenate([value[:prefix],np.zeros((idle,7))])
        self.source += len(value)
        return value
