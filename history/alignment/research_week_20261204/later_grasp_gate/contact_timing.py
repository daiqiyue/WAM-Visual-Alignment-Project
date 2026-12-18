"""Recover contact and goal intervals before and after each measured later return."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay as physical
from ..first_grasp_gate import shadow as earlier
from ..first_grasp_gate.physical_readback import trial
from . import direct


def runs(mask, minimum=1):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[int(lo), int(hi - 1)] for lo, hi in zip(changes[::2], changes[1::2], strict=True)
            if hi - lo >= minimum]


def timeline(progress, trace, tick):
    samples = trace.samples
    close = np.array([bool(row[0]) for row in samples])
    held = (np.array([row[1] for row in samples]) == 3) & close[:, None]
    positions = np.array([row[2] for row in samples])
    goals = np.array([row[3] for row in samples])
    assert tick < len(samples)
    return dict(summary=progress(trace), prefix=dict(close=close[:tick + 1], held=held[:tick + 1],
        positions=positions[:tick + 1], goals=goals[:tick + 1]), state=dict(
        closed_command_at_switch=bool(close[tick]), subjects={
            name: dict(held_at_switch=bool(held[tick, j]), sustained_contact_intervals=runs(held[:, j], 3),
                       xyz_at_switch_m=positions[tick, j].tolist(), xyz_at_end_m=positions[-1, j].tolist())
            for j, name in enumerate(trace.names)}, goals=[
            dict(predicate=predicate, true_intervals=runs(goals[:, j]))
            for j, predicate in enumerate(trace.goals)]))


def main():
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    home = direct.HERE
    reference = home/'physical_CPU_7609997'/'verified.json'
    old_check = read(reference)
    direct_summary = home/'direct_verified.json'
    frozen = direct.checked()
    assert old_check['summary'] == sha(direct_summary) and old_check['lock'] == sha(direct.LOCK)
    cases = earlier.checked()['records']
    out = home/f"timing_CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    original_progress = physical.progress
    records = []
    for previous in old_check['rows']:
        cid, tick = previous['case'], previous['tick']
        current = direct.verified(cid, frozen)
        before = Path(frozen['cases'][cid]['reference'])
        after = Path(current['path']).with_name('verified.json')
        assert sha(before) == previous['earlier_receipt'] and sha(Path(current['path'])) == previous['direct_receipt']
        measures, prefixes = {}, {}
        for arm, file in zip(('first_grasp', 'later_grasp'), (before, after), strict=True):
            _, spec = trial(file)
            with patch.object(physical, 'progress', lambda trace: timeline(original_progress, trace, tick)):
                values = physical.replay(cases[cid]['case'], spec, ControlEnv)
            assert values.pop('summary') == {k:v for k,v in previous[arm].items()
                                             if k not in ('outcome', 'steps', 'skipped_image_noise_code')}
            assert values['outcome'] == previous[arm]['outcome'] and values['steps'] == previous[arm]['steps']
            prefixes[arm] = values.pop('prefix')
            measures[arm] = values
        for key in prefixes['first_grasp']:
            np.testing.assert_array_equal(prefixes['first_grasp'][key], prefixes['later_grasp'][key])
        records.append(dict(case=cid, tick=tick, identical_physical_trace_through_switch=True, arms=measures))
        print('Verified exact switch contact timing',cid, tick,flush=True)
    assert len(records) == len(frozen['cases']) == 4
    write(out/'verified.json',dict(reference=sha(reference), source=sha(Path(__file__)), rows=records,
                                   policy_rollouts=0, plus_training_inputs=0))


if __name__ == '__main__':
    main()
