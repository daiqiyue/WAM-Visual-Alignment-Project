"""Run the matched release extension on the previous independent clean starts."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.placement_settle.packet_clean import signature
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load
from .carry_contact_replay import contact_names
from .carry_receiver_clean import ARTIFACT, grasp_indices
from .carry_receiver_clock import carry_profiles
from .early_receiver_clean import possible_windows
from .measure import HERE, W, make_pose
from .packet_descent_clean import CARRY, TASKS
from .release_timing_clock import ReleaseClock

PRIOR = HERE/'packet_descent_7578149'
ARMS = ('no_delay', 'wait', 'sequence', 'truth')


def execute(env, obs, clock):
    track = Trace(env)
    mug = track.names.index(track.subject_bodies['porcelain_mug_1'])
    actions, contacts = [], []
    opening = None
    done = False
    horizon = min(len(clock.donor['cmd']) + clock.delay, 520)
    while len(actions) < horizon and not done:
        packet = clock.packet(make_pose(obs), len(actions))
        if packet is None:
            break
        packet[:, 6] = np.where(packet[:, 6] < .5, 1, -1)
        for action in packet[:horizon-len(actions)]:
            step = len(actions)
            if clock.release-16 <= step <= clock.release + clock.delay:
                _, hit = contact_names(env)
                if hit:
                    contacts.append(step)
            if clock.inserted is not None and clock.inserted <= step < clock.inserted + clock.delay:
                assert action[6] == 1
                assert not action[3:6].any()
            if step == clock.release + clock.delay:
                assert step == clock.inserted + clock.delay and action[6] == -1
                track.samples.clear()
                track.record(env, None)
                relative = position(env, 'porcelain_mug_1') - position(env, 'plate_1')
                opening = dict(step=step, held=bool(track.samples[-1][1][mug] == 3),
                               relative_cm=(100 * relative).tolist())
            actions.append(action.copy())
            obs, _, terminal, _ = env.step(action.tolist())
            done = bool(terminal or env.check_success())
            if done:
                break
    goals = {'/'.join(g): bool(env.env._eval_predicate(g)) for g in track.goals}
    return np.stack(actions), int(env.check_success()), goals, contacts, opening


def run(task, out):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and task in TASKS
    folder = out/f'task_{task}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    recipe_path = HERE/'release_timing_reference.json'
    recipes = read(recipe_path)
    for key, digest in recipes['sources'].items():
        assert sha(Path(key)) == digest
    prior = read(PRIOR/'verified.json')
    prior_path = PRIOR/f'task_{task}/verified.json'
    tape = prior_path.with_name('actions.npz')
    for p in (prior_path, tape):
        assert sha(p) == prior['assets'][str(p)]
    prior_task = read(prior_path)
    old = {r['episode']: r for r in prior_task['rows']}
    recipe = dict(recipes['tasks'][str(task)], action_packet=recipes['action_packet'],
                  max_hold_steps=recipes['max_hold_steps'], prefix_guard=prior_task['recipe'])
    carry_path = CARRY/'verified.json'
    carry = {r['episode']: r for r in read(carry_path)['rows']
             if r['task'] == task and r['arm'] == 'rim_carry'}
    windows, grasp_source = grasp_indices(task, possible_windows(task))
    fit = ARTIFACT/'predictions.json'
    assert sha(fit) == read(ARTIFACT/'verified.json')['evidence'][str(fit)]
    plates = read(fit)
    scene = W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(scene) == read(scene.parent/'verified.json')['assets'][str(scene)]
    geometry = read(scene)
    stable = W/'scene_visual/stable_7558264'/f'task_{task}/reset.jsonl'
    starts = {r['episode']: r for line in stable.read_text().splitlines()
              if (r := json.loads(line))['arm'] == 'dino'}
    split, library = load(task)
    spec = labels.checked()['tasks'][str(task)]
    raw = {r['episode']: r for r in spec['records']}
    sources = (recipe_path, prior_path, tape, carry_path, grasp_source, fit, scene, stable,
               Path(__file__), HERE/'release_timing_clock.py', HERE/'release_timing_protocol.md')
    rows, traces = [], {}
    with np.load(tape) as archived, RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream, 'r') as db:
        for episode in split['val_ids']:
            assert raw[episode]['split'] == 'validation'
            base = old[episode]
            source = carry[episode]['source']
            fixed = dict(episode=episode, task=task, source=source, success=base['success'],
                         goals=base['goals'], opening=base.get('opening'), reused=True)
            rows.append(dict(fixed, arm='no_delay', contact_steps=base.get('contacts')))
            selected = windows.get(source, {})
            if not selected:
                assert base['reused']
                rows.extend(dict(fixed, arm=arm) for arm in ARMS[1:])
                continue
            window, = selected.items()
            g = db['data'][raw[episode]['raw_demo']]
            first, second = g['states'][:2]
            warm = g['actions'][0]
            xml = g.attrs['model_file']
            if isinstance(xml, bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml, labels.probe.mine.VENDOR/'libero/libero')
            original = archived[str(episode)]
            assert signature(original) == base['actions']
            layout = np.asarray(geometry[str(episode)]['dino'])
            plate = np.asarray(plates[str(episode)]['plate_1'])
            for arm in ARMS[1:]:
                random.seed(7)
                np.random.seed(7)
                env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(first)
                    env.step(warm.tolist())
                    obs = env.set_init_state(second)
                    robot = env.robots[0]
                    robot.controller.update(force=True)
                    data = env.sim.data
                    start = make_pose(obs)
                    actual = list(map(signature, (env.sim.get_state().flatten(), data.ctrl, data.qacc_warmstart,
                                                  start, robot.controller.goal_pos, robot.controller.goal_ori,
                                                  robot.gripper.current_action)))
                    assert actual == starts[episode]['start_hashes']
                    donor = choose(library, start, layout)
                    assert donor['e'] == source
                    ref = donor['pose'][:, :3]
                    shift = displacement(ref, np.vstack([ref[0], donor['points']]), np.vstack([start[:3], layout]))
                    revised, _ = carry_profiles(donor, shift, selected, plate)
                    def observe_truth():
                        return position(env, 'porcelain_mug_1'), position(env, 'plate_1')

                    clock = ReleaseClock(donor, revised, window, plate, recipe, arm,
                                         observe_truth if arm == 'truth' else None)
                    actions, success, goals, contacts, opening = execute(env, obs, clock)
                finally:
                    env.close()
                before_insert = min(clock.release, len(actions), len(original))
                np.testing.assert_array_equal(actions[:before_insert], original[:before_insert])
                if clock.inserted is None:
                    np.testing.assert_array_equal(actions, original)
                    assert success == base['success']
                else:
                    assert clock.inserted == clock.release
                if opening is not None:
                    assert clock.hold_steps == clock.delay
                observations = [o for o in clock.observations if o['physical_step'] < len(actions)]
                traces[f'{episode}/{arm}'] = actions
                rows.append(dict(episode=episode, task=task, source=source, arm=arm, success=success,
                                 goals=goals, reused=False, aligned_prefix_steps=before_insert, steps=len(actions),
                                 source_opening=clock.release, scheduled_opening=clock.release + clock.delay,
                                 actual_hold_steps=max(0, min(clock.delay, len(actions) - clock.release)),
                                 opening=opening, contact_steps=contacts, hold_observations=observations,
                                 last_observed_ready=observations[-1]['ready'] if observations else None,
                                 actions=signature(actions)))
                print(task, episode, arm, success, opening, flush=True)
    paths = folder/'actions.npz'
    np.savez_compressed(paths, **traces)
    write(folder/'verified.json', dict(rows=rows, actions=sha(paths), proof={str(p):sha(p) for p in sources}))


def seal(out):
    rows, assets = {}, {}
    for task in TASKS:
        p = out/f'task_{task}/verified.json'
        d = read(p)
        actions = p.with_name('actions.npz')
        assert sha(actions) == d['actions']
        assets.update({str(p): sha(p), str(actions): d['actions']})
        for row in d['rows']:
            key = (row['episode'], row['arm'])
            assert key not in rows
            rows[key] = row
    episodes = sorted({key[0] for key in rows})
    assert len(episodes) == 14 and len(rows) == 56
    assert sum(not r['reused'] for r in rows.values()) == 24
    scores = {arm: sum(rows[e, arm]['success'] for e in episodes) for arm in ARMS}
    assert scores['no_delay'] == read(PRIOR/'verified.json')['guard'] == 10
    paired = {}
    for control in ('no_delay', 'wait'):
        for arm in ('sequence', 'truth'):
            win = [e for e in episodes if rows[e, arm]['success'] > rows[e, control]['success']]
            loss = [e for e in episodes if rows[e, arm]['success'] < rows[e, control]['success']]
            paired[f'{arm}_vs_{control}'] = dict(gains=win, losses=loss)
    eligible = (scores['sequence'] > max(scores['no_delay'], scores['wait'])
                and len(paired['sequence_vs_no_delay']['losses']) <= 1)
    write(out/'verified.json', dict(scores=scores, paired=paired, rows=list(rows.values()), plus_inputs=0,
                                   plus_eligible=eligible, physical_trials=24, assets=assets))
    print(scores, paired, 'eligible', eligible, flush=True)


if __name__ == '__main__':
    out = Path(sys.argv[2]).absolute()
    if sys.argv[1] == 'seal':
        seal(out)
    else:
        run(int(sys.argv[1]), out)
