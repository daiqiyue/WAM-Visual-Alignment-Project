"""Keep the transport prefix and retrieve a compatible clean closing suffix."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage.mine import VENDOR
from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_registered_demo.run import choose, displacement
from .audit import DoorTrace, HERE, W, TASK

ARMS = ('original', 'wrist', 'hinge')
FIXTURE = 0


def registered_cuts(proof, data):
    rows = {r['episode']: r for r in data['rows'] if r['task'] == TASK and r['split'] == 'train'}
    assert set(rows) == set(proof['train_ids']) and not set(rows) & set(proof['val_ids'])
    cuts = {}
    for eid, item in rows.items():
        positive = next(row['raw_frame'] for row in item['rows']
                        if row['post_placement_open'] and row['approach_witnessed'])
        cut = ((positive-24)//8)*8
        mark = max((v for v in item['rows'] if v['raw_frame'] <= cut and v['post_placement_open']),
                   key=lambda v: v['raw_frame'])
        assert 0 <= cut-mark['raw_frame'] <= 3 and cut >= 8 and len(item['rows']) >= 25
        cuts[eid] = dict(step=cut, angle=mark['current_gap'], label_frame=mark['raw_frame'])
    return cuts


def choose_suffix(library, cuts, donor, points, original_shifts, wrist, gap, scale, arm):
    candidates = []
    for source in library:
        eid = source['e']
        offset = cuts[eid]['step']
        assert offset < len(source['cmd'])
        h = source['pose'][offset]
        translation = points[FIXTURE]-source['points'][FIXTURE]
        original = eid == donor['e']
        if original:
            translation = original_shifts[offset]
        distance = float(np.linalg.norm(h[:3]+translation-wrist[:3]))
        angle = float((Rotation.from_rotvec(h[3:6])*Rotation.from_rotvec(wrist[3:6]).inv()).magnitude())
        if not original and (distance > .08 or angle > .65):
            continue
        score = distance+.05*angle
        hinge_error = scale*abs(gap-cuts[eid]['angle'])
        if arm == 'hinge':
            score += .15*hinge_error
        candidates.append((score, eid, source, offset, translation, distance, angle, hinge_error))
    choice = min(candidates, key=lambda g: g[:2])
    cost, eid, source, offset, shift, distance, angle, hinge_error = choice
    shifts = original_shifts if eid == donor['e'] else np.broadcast_to(shift, (len(source['cmd']), 3))
    return source, offset, shifts, dict(source=eid, source_index=offset, room=len(candidates), wrist_distance_m=distance,
                                         wrist_rotation_rad=angle, hinge_error_rad=hinge_error, cost_m=cost)


def rollout(env, obs, library, cuts, points, arm, demo_initial):
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(o):
        return np.r_[o['robot0_eef_pos'], quat2axisangle(o['robot0_eef_quat'].copy()), o['robot0_gripper_qpos']]

    start = pose(obs)
    tip = start if demo_initial else start.astype(np.float32)
    donor = choose(library, tip.astype(float), points)
    h = donor['pose'][:, :3]
    shifts = displacement(h, np.vstack([h[0], donor['points']]), np.vstack([tip[:3], points]))
    src, k = donor, 0
    cut = cuts[donor['e']]['step']
    trace = DoorTrace(env)
    trace.record(obs)
    output, join = [], None
    while k < len(src['cmd']) and len(output) < 520:
        wrist = pose(obs)
        if not demo_initial:
            wrist = wrist.astype(np.float32)
        if len(output) == cut and arm != 'original':
            angle = trace.rows[-1][2]
            src, k, shifts, join = choose_suffix(library, cuts, donor, points, shifts, wrist, angle, trace.scale, arm)
            join.update(cut=cut, observed_gap=angle, placed_at_cut=trace.rows[-1][0])
        batch = commands(src, shifts, wrist, k).copy()
        batch[:, 6] = np.where(batch[:, 6] < .5, 1, -1)
        terminal = False
        for x in batch:
            obs, _, done, _ = env.step(x.tolist())
            output.append(x.copy())
            trace.record(obs)
            terminal = done or env.check_success()
            if terminal or len(output) == 520:
                break
        if terminal:
            break
        k += len(batch)
    actions = np.stack(output)
    data = dict(trace.summary(), success=bool(env.check_success()), original_source=donor['e'],
                final_source=src['e'], steps=len(actions), action_sha256=array_hash(actions), splice=join, planned_cut=cut)
    return data, actions


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    out = HERE / f"suffix_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    proof, library = load(TASK)
    support = ROOT/'alignment/v309_clean_fixture_label_pool/verified.json'
    cuts = registered_cuts(proof, read(support))
    assert proof['names'][FIXTURE] == 'microwave_1'
    fp = W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(fp) == read(fp.parent/'verified.json')['assets'][str(fp)]
    predictions = read(fp)
    rf = W/f'scene_visual/stable_7558264/task_{TASK}/reset.jsonl'
    references = {r['episode']:r for line in rf.read_text().splitlines()
                  if (r:=json.loads(line))['arm']=='dino'}
    spec = labels.checked()['tasks'][str(TASK)]
    raw = {q['episode']:q for q in spec['records']}

    def trials(eid, points, setup, expected, demo_initial):
        results = []
        for arm in ARMS:
            random.seed(7)
            np.random.seed(7)
            torch.manual_seed(7)
            env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
            try:
                env.seed(7)
                env.reset()
                obs = setup(env)
                result, actual = rollout(env, obs, library, cuts, points, arm, demo_initial)
            finally:
                env.close()
            if arm == 'original':
                baseline = actual
                if isinstance(expected, np.ndarray):
                    np.testing.assert_array_equal(actual, expected[:len(actual)])
                else:
                    assert result['action_sha256'] == expected['commands'], (eid, result, expected)
                    assert result['original_source'] == expected['source'] and result['steps'] == expected['executed']
                    assert int(result['success']) == expected['success']
            else:
                if result['splice'] is not None:
                    k = result['planned_cut']
                    assert k <= len(actual) and k <= len(baseline)
                    np.testing.assert_array_equal(actual[:k], baseline[:k])
                if result['final_source'] == result['original_source']:
                    np.testing.assert_array_equal(actual, baseline)
            results.append(dict(episode=eid, arm=arm, **result))
            print(eid,arm,result,flush=True)
        return results

    validation = []
    with RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream,'r') as db:
        for e in proof['val_ids']:
            assert raw[e]['split']=='validation' and predictions[str(e)]['task']==TASK and e not in cuts
            demo = db['data'][raw[e]['raw_demo']]
            s0,s1 = demo['states'][:2]
            warm = demo['actions'][0]
            xml = demo.attrs['model_file']
            if isinstance(xml, bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml, VENDOR/'libero/libero')
            expected = references[e]

            def setup(env):
                env.reset_from_xml_string(xml)
                env.set_init_state(s0)
                env.step(warm.tolist())
                obs = env.set_init_state(s1)
                robot = env.robots[0]
                robot.controller.update(force=True)
                d = env.sim.data
                pose8 = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                              obs['robot0_gripper_qpos']]
                start = (env.sim.get_state().flatten(), d.ctrl, d.qacc_warmstart, pose8, robot.controller.goal_pos,
                         robot.controller.goal_ori, robot.gripper.current_action)
                assert list(map(array_hash, start)) == expected['start_hashes']
                return obs

            validation.extend(trials(e,np.asarray(predictions[str(e)]['dino']),setup,expected,True))
    registry = W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    item, = (r for r in read(registry)['cases'] if r['case']['case_id']=='clean_t09_i07')
    path = Path(item['base'])
    saved = read(path)
    assert sha(path.parent/'actions.npy')==saved['actions']
    old = np.load(path.parent/'actions.npy')
    initial = torch.load(VENDOR/'libero/libero/init_files/libero_10'/
                         f"{item['case']['spec']['base_task_name']}.pruned_init", map_location='cpu', weights_only=False)[7]
    assert array_hash(np.asarray(initial,dtype=np.float64))==read(path.parent/'raw_initial_state_guard.json')['canonical_float64_sha256']

    def setup_benchmark(env):
        env.set_init_state(initial)
        for _ in range(10):
            obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        np.testing.assert_allclose(env.get_sim_state(),np.load(path.parent/'initial_sim_state.npy'),atol=1e-10,rtol=0)
        return obs

    benchmark = trials('clean_t09_i07', np.asarray(saved['scene_xyz']), setup_benchmark, old, False)
    scores = {a:sum(x['success'] for x in validation if x['arm']==a) for a in ARMS}
    write(out/'verified.json',dict(validation=validation, official_clean_diagnostic=benchmark, scores=scores,
                                    fit_vision=scores['hinge']>max(scores['original'],scores['wrist']),
                                    no_plus_training=True, new_plus_rollouts=0, n=len(proof['val_ids']), bank=cuts,
                                    sources={str(p):sha(p) for p in (Path(__file__),HERE/'suffix_protocol.md',support,fp,rf,registry)}))


if __name__ == '__main__':
    run()
