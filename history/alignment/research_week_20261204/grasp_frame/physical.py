"""Compare exact archived motion with object-frame tracking on exposed failures."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from v318_original_grasp_events import labels as clean

from ..background_carry_correction.early_visual import RetryRangeFile
from ..camera_geometry_gate.qualify import read, sha, write
from ..layout_support_diagnostic import closure_timing as timing, contact_retention as retention
from . import control


HERE = Path(__file__).resolve().parent
PLAN = HERE / 'physical_lock.json'
ARMS = ('replay', 'translation', 'object_frame')
SHARDS = 8


def freeze():
    old = read(timing.LOCK)
    evidence = timing.HERE / 'closure_timing_CPU_7601260/verified.json'
    verified = read(evidence)
    assert verified['lock'] == sha(timing.LOCK) and verified['new_policy_rollouts'] == 0
    assert set(old['cases']) == {r['case'] for r in verified['rows']} and len(old['cases']) == 18
    _, labels, sources = timing.read_bank()
    motion = read(timing.INSTRUCTIONS)['instruction_map']
    split = clean.checked()
    cases = {}
    for case, item in old['cases'].items():
        reference = item['reference']
        receipt = Path(reference['receipt'])
        task = motion[read(receipt)['first']['instruction']]
        record = labels[task][item['donor']]
        assert record['split'] == 'train'
        config = split['tasks'][str(task)]
        assert 'libero_10' in config['url'].lower() and 'libero-plus' not in config['url'].lower()
        begin, end = control.limits(item['original_close'], item['donor_contact'], item['original_reopen'])
        cases[case] = dict(task=task, source_raw=record['raw_demo'], begin=begin, end=end, **item)
        for key in ('actions', 'initial', 'receipt'):
            path = Path(reference[key])
            assert old['sources'][str(path)] == sha(path)
            sources[path] = sha(path)
    paths = (Path(__file__), Path(control.__file__), HERE / 'PHYSICAL.sbatch', HERE / 'protocol.md',
             clean.PLAN, Path(clean.__file__), Path(retention.__file__), timing.INSTRUCTIONS, timing.LOCK, evidence)
    sources.update({p: sha(p) for p in paths})
    write(PLAN, dict(sources={str(p): h for p, h in sources.items()}, cases=cases, arms=list(ARMS),
                     previous_timing=str(evidence), plus_training_inputs=0, original_policy_calls=0))


def center(world, target):
    domain = world.env
    name = getattr(domain.object_states_dict[target], 'parent_name', target)
    body = domain.obj_body_id[name]
    data = world.sim.data
    return data.body_xpos[body].copy(), Rotation.from_matrix(data.body_xmat[body].reshape(3, 3).copy())


def pose(obs):
    return np.r_[obs['robot0_eef_pos'], Rotation.from_quat(obs['robot0_eef_quat']).as_rotvec()]


def clean_reference(env, row, archive, spec, bank):
    from robosuite.utils.transform_utils import quat2axisangle

    demo = archive['data'][row['source_raw']]
    lib = row['donor']
    commands, poses = bank[f'e{lib}_cmd'], bank[f'e{lib}_pose']
    np.testing.assert_array_equal(demo['actions'][1:], commands)
    start = row['begin']
    assert row['end'] <= len(poses) == len(commands)
    data = demo.attrs['model_file']
    xml = data.decode() if isinstance(data, bytes) else data
    env.reset_from_xml_string(clean.probe.relocated(xml, (clean.probe.mine.VENDOR / 'libero/libero').resolve()))
    obs = env.set_init_state(demo['states'][start + 1])
    registered = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()), obs['robot0_gripper_qpos']]
    assert clean.qualified(registered, poses[start], spec['limits'])
    pos, rot = center(env, row['target'])
    return commands, poses, pos, rot


def adapt(factory, row, donor, arm, used, witness):
    commands, poses, donor_position, donor_rotation = donor

    def create(**kwargs):
        env = factory(**kwargs)
        step = env.step
        calls = 0
        previous = None
        desired = None
        packet = None

        def modified(cmd):
            nonlocal calls, previous, desired, packet
            index = calls - 10
            if index == row['begin']:
                current_position, current_rotation = center(env, row['target'])
                witness['state_sha256'] = sha256(env.get_sim_state().tobytes()).hexdigest()
                witness['position_gap_m'] = float(np.linalg.norm(current_position - donor_position))
                witness['angle_gap_deg'] = float(np.degrees((current_rotation * donor_rotation.inv()).magnitude()))
                desired = control.object_reference(poses, donor_position, donor_rotation,
                                                   current_position, current_rotation, arm == 'object_frame')
            if arm != 'replay' and row['begin'] <= index < row['end']:
                if index % control.PACKET == 0:
                    packet = control.commands(commands, desired, pose(previous), index)
                selected = packet[index % control.PACKET]
                assert selected[6] == cmd[6]
                cmd = selected.tolist()
            if index >= 0:
                used.append(cmd)
            output = step(cmd)
            previous = output[0]
            calls += 1
            return output

        env.step = modified
        return env

    return create


def verified_lift(data, row):
    """Find 2 cm rise under continuous bilateral closed contact."""
    begin, end = row['begin'], min(row['original_reopen'] + 1, len(data))
    touches = (data[begin:end, 0] > 0) & (data[begin:end, 1] == 3)
    indexes = np.where(touches)[0]
    groups = np.split(indexes, np.flatnonzero(np.diff(indexes) != 1) + 1)
    height = data[begin:end, 4]
    bouts = [height[group] for group in groups if len(group) >= 3]
    highest = max((float(np.max(bout) - bout[0]) for bout in bouts), default=0.)
    return dict(stable_bouts=len(bouts), highest_lift_m=highest, lifted=highest >= .02)


def run_case(env_factory, out, key, row, donor, old):
    ref = row['reference']
    tape = np.load(ref['actions'], allow_pickle=False)
    initial = np.load(ref['initial'], allow_pickle=False)
    reports = {}
    baseline = None
    common_state = None
    for arm in ARMS:
        samples, used, witness = [], [], {}
        observing = retention.observer(env_factory, row['target'], samples)
        trial = timing.counterfactual(adapt(observing, row, donor, arm, used, witness), row, tape, initial)
        applied, state = np.asarray(used), np.asarray(samples)
        assert state.shape == (len(applied) + 1, 8) and len(applied) == trial['steps']
        assert witness and len(applied) > row['begin']
        np.testing.assert_array_equal(applied[:, 6], tape[:len(applied), 6])
        np.testing.assert_array_equal(applied[:row['begin']], tape[:row['begin']])
        np.testing.assert_array_equal(applied[row['end']:], tape[row['end']:len(applied)])
        if arm == 'replay':
            assert trial == old and np.array_equal(applied, tape)
            baseline, common_state = state[:row['begin'] + 1].copy(), witness['state_sha256']
        else:
            assert witness['state_sha256'] == common_state
            np.testing.assert_array_equal(state[:row['begin'] + 1], baseline)
        predicates = [p for p in trial['progress']['predicates'] if p['goal'][0].lower() in ('on', 'in')
                      and p['goal'][1] == row['target']]
        assert predicates
        active = applied[row['begin']:row['end'], :6]
        report = dict(witness, **verified_lift(state, row), steps=trial['steps'], outcome=trial['outcome'],
                      stable_contact=trial['target_grasp_by_original_reopen'] is not None,
                      first_target_placed=all(p['at_end'] for p in predicates),
                      active_commands_changed=int(np.any(applied[:, :6] != tape[:len(applied), :6], axis=1).sum()),
                      active_coords_saturated=int((np.abs(active) == 1).sum()))
        reports[arm] = report
        np.save(out / f'{key}_{arm}_states.npy', state, allow_pickle=False)
        np.save(out / f'{key}_{arm}_actions.npy', applied, allow_pickle=False)
    write(out / f'{key}.json', dict(case=key, task=row['task'], target=row['target'], arms=reports, lock=sha(PLAN)))


def run(out, shard):
    import h5py
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = read(PLAN)
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    old = {row['case']: row['arms']['0'] for row in read(Path(plan['previous_timing']))['rows']}
    specs = clean.checked()['tasks']
    target = out / f'shard_{shard}'
    target.mkdir()
    prepare_simulator_logging(target)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    assert Path(sys.modules[ControlEnv.__module__].__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    cases = list(sorted(plan['cases'].items()))[shard::SHARDS]
    for task in sorted({row['task'] for _, row in cases}):
        spec = specs[str(task)]
        env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        env.seed(0)
        env.reset()
        try:
            with RetryRangeFile(spec['url'], byte_limit=96*1024**2) as stream, h5py.File(stream, 'r') as archive:
                with np.load(timing.BANK / f'task_{task}/library.npz', allow_pickle=False) as bank:
                    for name, row in cases:
                        if row['task'] == task:
                            donor = clean_reference(env, row, archive, spec, bank)
                            run_case(ControlEnv, target, name, row, donor, old[name])
                            print('Verified paired wrist control', name, flush=True)
        finally:
            env.close()


def report(out):
    plan = read(PLAN)
    paths = sorted(out.glob('shard_*/plus_long_*.json'))
    rows = [read(p) for p in paths]
    assert len(rows) == 18 and {r['case'] for r in rows} == set(plan['cases'])
    assert all(r['lock'] == sha(PLAN) for r in rows)
    metrics = ('stable_contact', 'lifted', 'first_target_placed', 'outcome')
    summaries = {arm: {key: sum(row['arms'][arm][key] for row in rows) for key in metrics} for arm in ARMS}
    paired = {arm: {key: dict(Counter(side for row in rows
                 if (side := int(row['arms'][arm][key]) - int(row['arms']['replay'][key])) != 0))
                 for key in metrics} for arm in ARMS[1:]}
    assets = paths + sorted(out.glob('shard_*/*.npy'))
    assert len(assets) == 18 * (1 + 2 * len(ARMS))
    write(out / 'verified.json', dict(lock=sha(PLAN), physical_trajectories=18 * len(ARMS), policy_rollouts=0,
          plus_training_inputs=0, summaries=summaries, paired=paired, rows=rows,
          sources={str(p): sha(p) for p in assets}))
    print('Paired physical results', summaries, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('freeze', 'run', 'report'))
    p.add_argument('--root', type=Path)
    p.add_argument('--shard', type=int)
    args = p.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.root, args.shard)
    else:
        report(args.root)
