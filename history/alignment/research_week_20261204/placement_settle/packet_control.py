"""Nominal release settling under the original eight-action observation cadence."""
import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.grasp_handoff.model import opening
from .control import norm_cap

ARMS=('base','timed_packet','aperture_packet')


class SettleClock:
    def __init__(self, donor, shift, events, floor, arm):
        self.donor=donor
        self.shift=shift
        self.events=events
        self.floor=floor
        self.arm=arm
        self.source=0
        self.pending=0
        self.active=None
        self.fired=set()
        self.checks=[]
        self.insertions=[]

    def packet(self,hand,physical_step):
        if self.pending:
            return self._settle(hand)
        if self.source>=len(self.donor['cmd']):
            return None
        k=self.source
        value=commands(self.donor,self.shift,hand,k)
        slot=next((r for r in range(k,k+len(value))
                   if r in self.events and r not in self.fired),None)
        if slot is not None:
            expected=opening(self.donor['pose'][slot])
            observed=opening(hand)
            threshold=.5*(expected+self.floor)
            aperture=expected>=self.floor+.006 and observed>=threshold
            self.checks.append(dict(source=slot,physical=physical_step+slot-k,
                              observed_m=observed,reference_m=expected,eligible_aperture=aperture))
            if self.arm=='timed_packet' or self.arm=='aperture_packet' and aperture:
                prefix=slot-k
                idle=8-prefix
                self.pending=16-idle
                self.source=slot
                self.fired.add(slot)
                event=dict(source=slot,physical=physical_step+prefix,threshold=threshold,
                           target=self.events[slot],capped=False,loss=False)
                self.insertions.append(event)
                self.active=dict(record=event,anchor=None)
                return np.concatenate([value[:prefix],np.zeros((idle,7))])
        self.source+=len(value)
        return value

    def _settle(self,hand):
        event=self.active['record']
        k=event['source']
        if self.active['anchor'] is None:
            self.active['anchor']=hand[:3].copy()
        p=self.donor['pose'][k]
        anchor=self.active['anchor']
        desired=p[:3]+self.shift[k]
        x=anchor+norm_cap(desired-anchor,.05)
        if np.linalg.norm(desired-anchor)>.05:
            event['capped']=True
        if self.arm=='aperture_packet' and opening(hand)<event['threshold']:
            event['loss']=True
        if event['loss']:
            feedback=np.zeros(6)
        else:
            rot=(Rotation.from_rotvec(p[3:6])*Rotation.from_rotvec(hand[3:6]).inv()).as_rotvec()
            feedback=np.clip(.25*np.r_[(x-hand[:3])/.05,rot/.5],-.4,.4)
        length=min(self.pending,8)
        output=np.repeat(np.r_[feedback,0.][None],length,axis=0)
        self.pending-=length
        if self.pending==0 and length<8:
            value=commands(self.donor,self.shift,hand,k)[:8-length]
            self.source+=len(value)
            output=np.concatenate([output,value])
        return output
