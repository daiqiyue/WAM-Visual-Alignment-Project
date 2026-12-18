"""Replay frozen early, late, and original action tapes and recover contact timing."""

import os
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay as replay
from ..first_grasp_gate.physical_readback import trial
from . import carry_return, early_native_return as early, verified_empty_return as late


def run(slot):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    lock = read(early.LOCK)
    if slot:
        summary = read(early.OUT / 'verified.json')
        assert summary['lock'] == sha(early.LOCK) and len(summary['rows']) == 16
    output = early.OUT / f"physics_{slot}_CPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    prepare_simulator_logging(output)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    development = read(late.PHYSICS.with_name('alarm_physics_lock.json'))['cases']
    before = {r['case']: r for r in read(late.REPORT)['paired']}
    with early.scoped():
        accepted = {cid: carry_return.accepted(cid) for cid in lock['groups'][slot]}
    rows = []
    for cid, receipt in accepted.items():
        assert receipt is not None
        entry = lock['cases'][cid]
        old_case = before[cid]
        sources = dict(original=Path(entry['parent']), late=Path(old_case['receipt']).with_name('verified.json'),
                       early=Path(receipt['path']).with_name('verified.json'))
        arms, actions = {}, {}
        reference = read(sources['original'])['first']
        expected = dict(original=entry['parent_success'], late=old_case['after'], early=receipt['success'])
        for name, path in sources.items():
            recorded, inputs = trial(path)
            assert recorded['case'] == cid and recorded['first'] == reference
            assert recorded['success'] == expected[name]
            actions[name] = np.load(inputs['actions'], allow_pickle=False)
            arms[name] = replay.replay(development[cid]['case'], inputs, ControlEnv)
            assert bool(arms[name]['outcome']) == expected[name]
        changes = {}
        for arm, time in (('early', entry['proposal']['tick']), ('late', entry['proposal']['late_tick'])):
            np.testing.assert_array_equal(actions[arm][:time], actions['original'][:time])
            size = min(len(actions[arm]), len(actions['original']))
            diff = np.flatnonzero(np.any(actions[arm][:size] != actions['original'][:size], axis=1))
            changes[arm] = int(diff[0]) if len(diff) else None
        rows.append(dict(case=cid, role=entry['proposal']['role'], first_command_change=changes,
                         arms=arms, receipts={str(p): sha(p) for p in sources.values()}))
        print('Early takeover physics', cid, expected, changes, flush=True)
    write(output / 'verified.json', dict(lock=sha(early.LOCK), slot=slot, rows=rows, source=sha(Path(__file__)),
                                        plus_training_inputs=0, new_policy_rollouts=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('slot', type=int)
    run(cli.parse_args().slot)
