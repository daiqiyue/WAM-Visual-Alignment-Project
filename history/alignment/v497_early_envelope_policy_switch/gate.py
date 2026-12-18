"""Detect consecutive early departures from the original-clean approach range."""

import numpy as np

from v494_pregrasp_policy_switch.gate import Gate as PathGate, label


class Gate(PathGate):
    def reset(self):
        super().reset()
        self.initial_xyz=None
        self.previous_outside=False

    def observe(self,instruction,proprio):
        task=label(instruction)
        if self.task is None:
            self.task=task
        assert task==self.task
        xyz=np.asarray(proprio,dtype=np.float64)[:3]
        assert xyz.shape==(3,) and np.isfinite(xyz).all()
        if self.initial_xyz is None:
            self.initial_xyz=xyz.copy()
        point=self.rules[task].get(str(self.calls*8))
        eligible=point is not None and not self.had_closing and self.closing==0
        distance=float(np.linalg.norm(xyz-self.initial_xyz-point['center'])) if eligible else None
        outside=bool(eligible and distance>point['radius'])
        trigger=not self.switch and self.previous_outside and outside
        self.switch|=trigger
        self.previous_outside=outside
        self.calls+=1
        return dict(mode='donor' if self.switch else 'anchor',trigger=trigger,eligible=eligible,outside=outside,
                    distance=distance,envelope_radius=point['radius'] if eligible else None,closed_streak=self.closing,
                    executed_sustained_close=self.had_closing)


def fixture():
    reference={'center':[0.,0.,0.],'radius':.08}
    a=Gate({'lab':{'8':reference,'16':reference,'24':reference}})
    assert not a.observe('lab',[.3,0.,0.])['trigger']
    a.record([False]*8)
    assert a.observe('lab',[.4,0.,0.])['outside']
    a.record([False]*8)
    assert a.observe('lab',[.41,0.,0.])['trigger']
    a.record([True]*8)
    assert a.observe('lab',[.5,0.,0.])['mode']=='donor'
    a.reset()
    assert a.observe('lab',[.5,0.,0.])['mode']=='anchor'
    a.record([True]*8)
    assert not a.observe('lab',[.7,0.,0.])['eligible']
