"""Fuse the two same-seed plans that cover a midpoint's next four commands."""

import numpy as np

from .calibrate import blend, can_mix


class MidpointMixer:
    def __init__(self, weight):
        self.weight = np.asarray(weight,dtype=np.float64)
        assert self.weight.shape == (4,) and ((0 <= self.weight) & (self.weight <= 1)).all()
        self.reset()

    def reset(self):
        self.tail = None
        self.calls = 0

    def apply(self, raw, seed):
        assert raw.shape == (8,7) and np.isfinite(raw).all()
        assert np.isin(raw[:,6],[0.,1.]).all()
        even = self.calls % 2 == 0
        self.calls += 1
        if even:
            assert self.tail is None
            self.tail = raw[4:].copy(),seed
            return raw.copy(),False
        tail, old_seed = self.tail
        assert seed == old_seed
        self.tail = None
        result = raw.copy()
        result[:4] = blend(tail,raw[:4],self.weight)
        assert np.array_equal(raw[:,6],result[:,6])
        return result,can_mix(tail,raw[:4])


def self_test():
    policy = MidpointMixer([.25,.5,.75,1.])
    first = np.zeros((8,7),dtype=np.float64)
    next_block = np.ones((8,7),dtype=np.float64)
    next_block[:,6] = 0
    plan, changed = policy.apply(first,7)
    np.testing.assert_array_equal(plan,first)
    assert not changed
    plan, changed = policy.apply(next_block,7)
    np.testing.assert_array_equal(plan[:4,0],policy.weight)
    np.testing.assert_array_equal(plan[4:],next_block[4:])
    assert changed
    policy.apply(first,8)
    next_block[2,6] = 1.
    plan, changed = policy.apply(next_block,8)
    np.testing.assert_array_equal(plan,next_block)
    assert not changed
    policy.apply(first,9)
    policy.reset()
    plan, changed = policy.apply(next_block,7)
    np.testing.assert_array_equal(plan,next_block)
    assert not changed
