"""Ensure all three projected-region actions read one native memory and seed."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from v33.common import sha, write

from . import probe


def run():
    field = probe.cue.CleanExternalCue()
    instruction = next(name for name in field.priors if field.weights(name).any())
    observation = SimpleNamespace(instruction=instruction)
    memory = [torch.zeros(1,784,2) for _ in range(8)]
    runtime = object()
    marks, current = [], []
    output = np.zeros((8,7),dtype=np.float64)
    output[:,6] = 1

    @contextmanager
    def applied(rt, weights):
        assert rt is runtime and not current and weights.shape==(196,) and weights.device.type=='cpu'
        current.append(weights.numpy().copy())
        try:
            yield list(range(8))*4
        finally:
            current.clear()

    def native(rt, obs, seed, features):
        assert rt is runtime and obs is observation and seed==11 and features is memory
        marks.append(current[0].copy() if current else None)
        return output.copy()

    regional = probe.replay.slots.regional
    with (patch.object(regional,'memory',return_value=memory) as source,
          patch.object(regional,'action',side_effect=native),patch.object(probe.reader,'applied',side_effect=applied)):
        blocks,note=probe.actions(runtime,observation,11,field)
        source.assert_called_once_with(runtime,observation,11)
    assert list(blocks)==list(probe.ARMS) and len(marks)==3 and marks[0] is None
    assert all(block==output.tolist() for block in blocks.values())
    for shifted,seen in enumerate(marks[1:]):
        np.testing.assert_array_equal(seen,field.weights(instruction,bool(shifted)).ravel())
    assert note['area']==np.count_nonzero(marks[1])==np.count_nonzero(marks[2])
    root = Path(__file__).resolve().parent
    receipt=root/'action_cpu_check.json'
    assert not receipt.exists()
    write(receipt,dict(sources={str(f):sha(f) for f in (Path(__file__),Path(probe.__file__),Path(probe.cue.__file__))},
                       same_memory=True,same_seed=True,arms=3,optimizer_updates=0,new_rollouts=0))
    print('PROJECTED_GRASP_FROZEN_ACTION_FIXTURE_PASSED',flush=True)


if __name__=='__main__':
    run()
