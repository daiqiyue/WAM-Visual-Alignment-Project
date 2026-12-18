"""Plate feedback on the frozen eight-action settling clock."""

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.placement_settle.packet_control import SettleClock, norm_cap
from research_week_20261204.scene_visual.commands import commands


class ReceiverClock(SettleClock):
    def __init__(self,donor,shift,events,floor,receiver):
        super().__init__(donor,shift,{k:v['name'] for k,v in events.items()},floor,'timed_packet')
        self.offsets = events
        self.receiver = receiver

    def _settle(self,hand):
        event = self.active['record']
        k = event['source']
        if self.active['anchor'] is None:
            self.active['anchor'] = hand[:3].copy()
        anchor = self.active['anchor']
        reference = self.donor['pose'][k]
        parts = self.offsets[k]
        plate = self.receiver(parts['name'])
        rotation = Rotation.from_rotvec(hand[3:6])
        grasped = hand[:3]+rotation.apply(parts['object_in_hand'])
        desired = hand[:3]+plate+parts['object_to_plate']-grasped
        target = anchor+norm_cap(desired-anchor,.05)
        if np.linalg.norm(desired-anchor)>.05:
            event['capped'] = True
        angle = (Rotation.from_rotvec(reference[3:6])*rotation.inv()).as_rotvec()
        move = np.clip(.25*np.r_[(target-hand[:3])/.05,angle/.5],-.4,.4)
        event.setdefault('feedback',[]).append(dict(plate=plate.tolist(),held=grasped.tolist(),target=target.tolist()))
        length = min(self.pending,8)
        packet = np.repeat(np.r_[move,0.][None],length,axis=0)
        self.pending -= length
        if self.pending==0 and length<8:
            rest = commands(self.donor,self.shift,hand,k)[:8-length]
            self.source += len(rest)
            packet = np.concatenate([packet,rest])
        return packet
