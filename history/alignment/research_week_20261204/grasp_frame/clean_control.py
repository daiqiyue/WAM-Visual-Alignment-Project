"""Pair the verified clean retrieval controls with local true-position tracking."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from v318_original_grasp_events import labels as clean

from ..background_carry_correction.early_visual import RetryRangeFile
from ..camera_geometry_gate.qualify import read, sha, write
from ..layout_support_diagnostic import closure_timing as timing
from ..scene_registered_demo.run import choose, displacement
from . import control, physical
from .pinch_labels import select


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'clean_control_recovery_lock.json'
WEEK = HERE.parent
SCENE = WEEK / 'scene_visual'
OLD = SCENE / 'stable_7558264'
VISION = SCENE / 'GPU_7557977'
ARMS = ('router', 'local_xyz')


def freeze():
    experiment = physical.HERE / 'physical_CPU_7602358/verified.json'
    evidence = read(experiment)
    assert evidence['lock'] == sha(physical.PLAN) and evidence['plus_training_inputs'] == 0
    assert evidence['summaries']['translation']['lifted'] >= evidence['summaries']['replay']['lifted'] + 3
    assert evidence['summaries']['translation']['first_target_placed'] > evidence['summaries']['replay']['first_target_placed']
    paths = [Path(__file__), Path(physical.__file__), Path(control.__file__), HERE / 'clean_control_protocol.md',
             HERE / 'CLEAN_CONTROL.sbatch', old_proof := OLD / 'verified.json', experiment,
             VISION / 'verified.json', prediction := VISION / 'validation_predictions.json', clean.PLAN,
             OLD / 'cases.csv']
    assert sha(prediction) == read(VISION / 'verified.json')['assets'][str(prediction)]
    _, labels, sources = timing.read_bank()
    assert read(old_proof)['cases'] == sha(OLD / 'cases.csv')
    rows = {}
    schedules = {}
    for task, group in labels.items():
        bank = timing.BANK / f'task_{task}/library.npz'
        receipt = read(bank.with_name('verified.json'))
        log = OLD / f'task_{task}/reset.jsonl'
        paths.append(log)
        old = [json.loads(line) for line in log.read_text().splitlines()]
        rows[task] = {r['episode']: r for r in old if r['arm'] == 'dino'}
        assert set(rows[task]) == set(receipt['val_ids'])
        task_events = {}
        with np.load(bank, allow_pickle=False) as archive:
            for e in receipt['train_ids']:
                label = group[e]
                assert label['split'] == 'train'
                event = select(label)
                if event is None:
                    continue
                frame, target = event
                segment = timing.closing_span(archive[f'e{e}_cmd'][:, 6], frame)
                if segment is None:
                    continue
                close, reopen = segment
                begin, end = control.limits(close, frame, reopen)
                task_events[e] = dict(role=target, begin=begin, end=end, contact=frame, donor=e, source_raw=label['raw_demo'])
        schedules[task] = task_events
    assert sum(map(len, rows.values())) == 70
    sources.update({p: sha(p) for p in paths})
    write(LOCK, dict(sources={str(p): h for p, h in sources.items()}, original_clean_only=True,
                     references=rows, schedules=schedules, arms=list(ARMS), plus_training_inputs=0))


def get_pose(obs):
    from robosuite.utils.transform_utils import quat2axisangle

    return np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()), obs['robot0_gripper_qpos']]


def env_setup(factory, spec, xml, s0, s1, warm):
    random.seed(7)
    np.random.seed(7)
    env = factory(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(7)
    env.reset()
    env.reset_from_xml_string(xml)
    env.set_init_state(s0)
    env.step(warm.tolist())
    obs = env.set_init_state(s1)
    env.robots[0].controller.update(force=True)
    controller = env.robots[0].controller
    data = env.sim.data
    arrays = (env.sim.get_state().flatten(), data.ctrl, data.qacc_warmstart, get_pose(obs),
              controller.goal_pos, controller.goal_ori, env.robots[0].gripper.current_action)
    digests = [sha256(np.asarray(x).tobytes()).hexdigest() for x in arrays]
    return env, obs, digests


def run_episode(env, obs, requested, train, schedule, donor_local):
    start = get_pose(obs)
    donor = choose(train, start, requested)
    plan = schedule.get(str(donor['e']))
    original = donor['pose']
    shift = displacement(original[:, :3], np.vstack([original[0, :3], donor['points']]),
                         np.vstack([start[:3], requested]))
    default = np.c_[original[:, :3] + shift, original[:, 3:6]]
    effective = default
    commands = []
    active_frames = 0
    for k, raw in enumerate(donor['cmd']):
        if k % control.PACKET == 0:
            active = donor_local is not None and plan is not None and plan['begin'] <= k < plan['end']
            if active and k == plan['begin']:
                true_pos, _ = physical.center(env, plan['role'])
                cached_position = donor_local[donor['e']]
                anchored = control.object_reference(original, cached_position, Rotation.identity(),
                                                    true_pos, Rotation.identity(), False)
                effective = anchored
            desired = effective if active else default
            delta = control.correction(desired[k], get_pose(obs))
            active_frames += control.PACKET if active else 0
        value = raw.copy()
        value[:6] = np.clip(value[:6] + delta, -1, 1)
        commands.append(value.copy())
        obs, _, done, _ = env.step(value.tolist())
        success = bool(env.check_success())
        if done or success:
            break
    return donor['e'], np.stack(commands), success, active_frames


def run(root, task):
    import h5py
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('MUJOCO_GL') == 'disable'
    contract = read(LOCK)
    assert contract['plus_training_inputs'] == 0 and all(sha(Path(p)) == h for p, h in contract['sources'].items())
    bank_path = timing.BANK / f'task_{task}/library.npz'
    receipt = read(bank_path.with_name('verified.json'))
    original = contract['references'][str(task)]
    schedule = contract['schedules'][str(task)]
    spec = clean.checked()['tasks'][str(task)]
    records = {r['episode']: r for r in spec['records']}
    predictions = read(VISION / 'validation_predictions.json')
    folder = root / f'task_{task}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    sys.path.insert(0, str(clean.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(clean.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    results, donor_local = [], {}
    with (RetryRangeFile(spec['url'], byte_limit=260*1024**2) as stream,
          h5py.File(stream, 'r') as archive,
          np.load(bank_path, allow_pickle=False) as bank):
        train = [dict(e=e, pose=bank[f'e{e}_pose'], cmd=bank[f'e{e}_cmd'], points=bank[f'e{e}_points'])
                 for e in receipt['train_ids']]
        for e in receipt['val_ids']:
            record = records[e]
            assert record['split'] == 'validation' and e not in receipt['train_ids']
            demo = archive['data'][record['raw_demo']]
            xml = demo.attrs['model_file']
            xml = clean.probe.relocated(xml.decode() if isinstance(xml, bytes) else xml,
                                        (clean.probe.mine.VENDOR / 'libero/libero').resolve())
            s0, s1 = demo['states'][:2]
            warm = demo['actions'][0]
            requested = np.asarray(predictions[str(e)]['dino'])
            expected = original[str(e)]
            assert predictions[str(e)]['task'] == task
            baseline = None
            armed = None
            for arm in ARMS:
                if arm == 'local_xyz':
                    donor = armed['donor']
                    event = schedule.get(str(donor))
                    if event is not None and donor not in donor_local:
                        source_env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
                        source_env.seed(7)
                        source_env.reset()
                        try:
                            _, _, pos, _ = physical.clean_reference(source_env, dict(event, target=event['role']), archive, spec, bank)
                            donor_local[donor] = pos
                        finally:
                            source_env.close()
                env, obs, first = env_setup(ControlEnv, spec, xml, s0, s1, warm)
                try:
                    if arm == 'router':
                        source, tape, score, affected = run_episode(env, obs, requested, train, schedule, None)
                        assert source == expected['source'] and len(tape) == expected['executed'] and score == bool(expected['success'])
                        assert sha256(tape.tobytes()).hexdigest() == expected['commands'] and first == expected['start_hashes']
                        baseline = tape.copy()
                        armed = dict(donor=source, baseline_success=score, baseline_steps=len(tape),
                                     identically_reproduced_baseline=True, reset=first)
                    else:
                        assert first == armed['reset']
                        source, tape, score, affected = run_episode(env, obs, requested, train, schedule, donor_local)
                        assert source == donor
                        before = event['begin'] if event else len(baseline)
                        np.testing.assert_array_equal(baseline[:before], tape[:before])
                        np.testing.assert_array_equal(baseline[:len(tape), 6], tape[:len(baseline), 6])
                        armed.update(translation_success=score, translation_steps=len(tape), active_commands=affected)
                finally:
                    env.close()
            results.append(dict(armed, episode=e, task=task, source_split='train', start_split='validation'))
            print('Verified clean grasp-frame pair', task, e, armed['baseline_success'], armed['translation_success'], flush=True)
    write(folder / 'completed.json', dict(lock=sha(LOCK), task=task, rows=results, plus_training_inputs=0))


def report(root):
    paths = sorted(root.glob('task_*/completed.json'))
    all_tasks = [read(path) for path in paths]
    assert len(all_tasks) == 10 and all(v['lock'] == sha(LOCK) for v in all_tasks)
    rows = [r for part in all_tasks for r in part['rows']]
    assert len(rows) == 70 and len({r['episode'] for r in rows}) == 70
    assert all(r['identically_reproduced_baseline'] for r in rows)
    summary = dict(baseline_success=sum(r['baseline_success'] for r in rows),
                   translation_success=sum(r['translation_success'] for r in rows),
                   gains=sum(r['translation_success'] and not r['baseline_success'] for r in rows),
                   losses=sum(r['baseline_success'] and not r['translation_success'] for r in rows),
                   activated=sum(r['active_commands'] > 0 for r in rows))
    write(root / 'verified.json', dict(lock=sha(LOCK), rows=rows, summary=summary, plus_training_inputs=0,
                                    sources={str(p): sha(p) for p in paths}, policy_rollouts=0))
    print('Clean translated-grasp qualification', summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--task', type=int)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.root, args.task)
    else:
        report(args.root)
