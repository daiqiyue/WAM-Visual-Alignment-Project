"""Capture the live inputs of the failed empty-carry qualification."""

import os
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import sha, write
from . import carry_check, carry_return


class StopBeforeIntervention(BaseException):
    pass


def main():
    plan = carry_return.checked()
    cid, = plan['groups'][0]
    expected = plan['cases'][cid]['proposal']
    call = carry_return.CarryGuard.__call__
    samples = []

    def observe(self, current, seed):
        tick = self.policy.calls * carry_check.PACKET
        if tick >= expected['tick'] - 16:
            task = self.policy.names.get(current.instruction)
            prefix = np.asarray(self.fallback.early.commands)
            options = carry_check.eligible_ticks(prefix, self.bank[task], self.schedules[task],
                                                  self.floors[task], tick)
            pair = carry_check.widths([self.poses[-1], current.proprio]).tolist()
            record = dict(tick=tick, task=task, instruction=current.instruction, aperture_pair=pair,
                          chosen=self.policy.choice, donor=self.policy.selected['e'],
                          native_switch=self.fallback.switch, early_switch=self.fallback.early.switch,
                          in_schedule=tick in self.times[task], candidates=options,
                          trailing_executed_gripper=prefix[-24:].tolist(), pose=current.proprio.tolist())
            samples.append(record)
            print('Live aperture inputs', record, flush=True)
            if tick == expected['tick']:
                output = carry_return.HERE / f"carry_readback_{os.environ['SLURM_JOB_ID']}.json"
                write(output, dict(lock=sha(carry_return.LOCK), case=cid, expected=expected, samples=samples,
                                   case_scores=0, implementation='observe live prefix, stop before return'))
                raise StopBeforeIntervention
        return call(self, current, seed)

    try:
        with patch.object(carry_return.CarryGuard, '__call__', observe):
            carry_return.run(0)
    except StopBeforeIntervention:
        return
    raise AssertionError('No diagnostic witness')


if __name__ == '__main__':
    main()
