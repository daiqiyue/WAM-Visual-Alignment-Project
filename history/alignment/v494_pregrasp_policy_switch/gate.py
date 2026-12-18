"""Track whether the first approach has exceeded its clean limits."""

import numpy as np

from v425_clean_trajectory_switch.gate import label


class Gate:
    def __init__(self, rules):
        self.rules = rules
        self.reset()

    def reset(self):
        self.switch = False
        self.calls = 0
        self.task = None
        self.last_xyz = None
        self.travel = 0.
        self.closing = 0
        self.had_closing = False

    def observe(self, instruction, proprio):
        task = label(instruction)
        if self.task is None:
            self.task = task
        assert self.task == task
        xyz = np.asarray(proprio, dtype=np.float64)[:3]
        assert xyz.shape == (3,) and np.isfinite(xyz).all()
        if self.last_xyz is not None:
            self.travel += float(np.linalg.norm(xyz - self.last_xyz))
        self.last_xyz = xyz.copy()
        step = 8*self.calls
        limit = self.rules[task]
        eligible = not self.had_closing and self.closing == 0
        trigger = not self.switch and eligible and step > limit['step'] and self.travel > limit['metres']
        self.switch |= trigger
        self.calls += 1
        return dict(mode='donor' if self.switch else 'anchor', trigger=trigger, eligible=eligible,
                    travel=self.travel, elapsed_limit=limit['step'], path_limit=limit['metres'], closed_streak=self.closing,
                    executed_sustained_close=self.had_closing)

    def record(self, closed):
        for command in closed:
            self.closing = self.closing + 1 if command else 0
            self.had_closing |= self.closing >= 8


def fixture():
    a = Gate({'probe': {'step': 6, 'metres': .1}})
    assert not a.observe('probe', [0.,0.,0.])['trigger']
    a.record([False]*8)
    assert a.observe('probe', [.2,0.,0.])['trigger']
    assert a.observe('probe', [.3,0.,0.])['mode'] == 'donor'
    a.reset()
    a.observe('probe', [0.,0.,0.])
    a.record([False]*4 + [True]*4)
    assert not a.observe('probe', [.2,0.,0.])['eligible']
    a.record([True]*4 + [False]*4)
    assert not a.observe('probe', [.3,0.,0.])['eligible']
    assert a.had_closing and a.closing==0
