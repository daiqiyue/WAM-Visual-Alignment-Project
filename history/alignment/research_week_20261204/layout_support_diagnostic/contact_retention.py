"""Observe contact duration and lift without changing the completed timing trials."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from .closure_timing import HERE, LOCK, alter, counterfactual


TIMING = HERE / 'closure_timing_CPU_7601260/verified.json'
SOURCES = HERE / 'closure_timing_readback.json'
PLAN = HERE / 'contact_retention_lock.json'
OFFSETS = (0, -8, -4)


def freeze():
    timing = read(TIMING)
    assert timing['lock'] == sha(LOCK)
    assert timing['headless_trajectories'] == 90 and timing['new_policy_rollouts'] == 0
    choices = sorted(row['case'] for row in timing['rows']
                     if any(row['arms'][str(k)]['target_grasp_by_original_reopen'] is not None
                            for k in OFFSETS if k < 0))
    assert len(choices) == read(SOURCES)['contact_with_either_earlier_shift'] == 8
    files = (TIMING, LOCK, SOURCES, Path(__file__), HERE / 'closure_timing.py', HERE / 'CONTACT_RETENTION.sbatch')
    write(PLAN, dict(cases=choices, offsets=list(OFFSETS), sources={str(p): sha(p) for p in files},
                     scope='Exact repeats on all eight observed timing-sensitive starts; physics logging only.',
                     lift_threshold_m=0.02, original_policy_calls=0, plus_training_inputs=0))


def observer(control_env, target, samples):
    from v149_background_contact_replay.replay import Trace, touching

    def create(**kwargs):
        env = control_env(**kwargs)
        step = env.step
        step_count = 0

        def record(cmd):
            nonlocal step_count
            transition = step(cmd)
            step_count += 1
            if step_count == 10:
                trace = Trace(env)
                column = trace.names.index(trace.subject_bodies[target])
                observed.update(body=trace.bodies[column], subject=trace.targets[column], fingers=trace.finger_geoms)
            if step_count >= 10:
                data = env.sim.data
                pairs = [(data.contact[k].geom1, data.contact[k].geom2) for k in range(data.ncon)]
                bits, = touching(pairs, *observed['fingers'], [observed['subject']])
                wrist = data.site_xpos[env.robots[0].eef_site_id]
                samples.append([int(step_count > 10 and cmd[6] > 0), bits,
                                *data.body_xpos[observed['body']].tolist(), *wrist.tolist()])
            return transition

        observed = {}
        env.step = record
        return env

    return create


def measurements(samples, trial, reopen, lift_threshold):
    values = np.asarray(samples)
    assert values.shape == (trial['steps']+1, 8)
    stop = min(reopen, len(values)-1)
    held = (values[:stop+1, 0] == 1) & (values[:stop+1, 1] == 3)
    starts = np.flatnonzero(held & ~np.r_[False, held[:-1]])
    ends = np.flatnonzero(held & ~np.r_[held[1:], False]) + 1
    sustained = [(int(start), int(end)) for start,end in zip(starts, ends) if end-start >= 3]
    expected = trial['target_grasp_by_original_reopen']
    assert (sustained[0][0] if sustained else None) == expected
    maximum = float(np.max(values[:stop+1, 4] - values[0, 4]))
    if not sustained:
        return dict(grasp_step=None, max_height_from_start_m=maximum)
    first, end = sustained[0]
    in_hold = values[first:end]
    dx = in_hold[:, 2:5] - in_hold[0, 2:5]
    drift = (in_hold[:, 2:5] - in_hold[:, 5:8]) - (in_hold[0, 2:5] - in_hold[0, 5:8])
    height = float(np.max(dx[:, 2]))
    return dict(grasp_step=first, contiguous_contact_steps=end-first,
                first_contact_ended_before_reopening=(end <= reopen) if stop == reopen else None,
                any_bilateral_contact_immediately_before_reopening=bool(held[reopen]) if stop == reopen else None,
                max_height_from_start_m=maximum, lift_during_first_contact_m=height,
                lift_at_least_two_cm_during_first_contact=height >= lift_threshold,
                max_object_wrist_relative_drift_m=float(np.max(np.linalg.norm(drift, axis=1))))


def run(root, shard):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan, original, known = read(PLAN), read(LOCK), read(TIMING)
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    cid = plan['cases'][shard]
    output = root / cid
    output.mkdir()
    prepare_simulator_logging(output)
    torch.set_num_threads(1)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    item = original['cases'][cid]
    files = item['reference']
    for key in ('actions', 'initial'):
        assert sha(Path(files[key])) == original['sources'][files[key]]
    actions = np.load(files['actions'], allow_pickle=False)
    initial = np.load(files['initial'], allow_pickle=False)
    expected, = (row['arms'] for row in known['rows'] if row['case'] == cid)
    metrics = {}
    for offset in plan['offsets']:
        samples = []
        commands = alter(actions, item['original_close'], offset)
        trial = counterfactual(observer(env_wrapper.ControlEnv, item['target'], samples), item, commands, initial)
        assert trial == expected[str(offset)]
        metrics[str(offset)] = measurements(samples, trial, item['original_reopen'], plan['lift_threshold_m'])
        np.save(output / f'states_{offset}.npy', np.asarray(samples), allow_pickle=False)
    write(output / 'completed.json', dict(lock=sha(PLAN), case=cid, target=item['target'], arms=metrics,
                                           exact_timing_trials_reproduced=3))


def report(root):
    plan = read(PLAN)
    records = [root / case / 'completed.json' for case in plan['cases']]
    rows = [read(p) for p in records]
    assert all(r['lock'] == sha(PLAN) and r['exact_timing_trials_reproduced'] == 3 for r in rows)
    assert set(plan['cases']) == {r['case'] for r in rows}
    assets = records + [p.parent / f'states_{k}.npy' for p in records for k in OFFSETS]
    write(root / 'verified.json', dict(lock=sha(PLAN), rows=rows, sources={str(p): sha(p) for p in assets},
                                      repeated_physical_trajectories=len(rows)*3,
                                      policy_rollouts=0, plus_training_inputs=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.root, args.shard)
    else:
        report(args.root)
