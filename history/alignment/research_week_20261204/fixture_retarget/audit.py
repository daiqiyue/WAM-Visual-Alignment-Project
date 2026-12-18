"""Measure object, fixture and hand kinematics on fixed archived action streams."""

import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage.mine import predicates, VENDOR
from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from research_week_20261204.scene_registered_demo.run import displacement

HERE = Path(__file__).resolve().parent
W = HERE.parent
TASK = 2
BENCH_TASK = 9


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


class DoorTrace:
    def __init__(self, env):
        self.env = env
        self.place, self.close, joint, self.address, self.scale = predicates(env)
        model = env.sim.model
        jid = model.joint_name2id(joint)
        self.door = int(model.jnt_bodyid[jid])
        fixture = int(model.body_parentid[self.door])
        bodies = [str(x) for x in model.body_names]
        self.panel = set(np.flatnonzero(model.geom_bodyid == self.door))
        self.frame = set(np.flatnonzero(model.geom_bodyid == fixture))
        self.robot = {i for i, b in enumerate(model.geom_bodyid) if bodies[b].startswith(('robot0', 'gripper0'))}
        assert self.panel and self.frame and self.robot
        self.rows = []

    def record(self, obs):
        env = self.env
        data = env.sim.data
        wrist = obs['robot0_eef_pos']
        frame_xyz = (data.body_xmat[self.door].reshape(3, 3).T @ (wrist - data.body_xpos[self.door]))
        touch_panel, touch_frame = False, False
        for k in range(data.ncon):
            a, b = data.contact[k].geom1, data.contact[k].geom2
            a, b = (b, a) if b in self.robot else (a, b)
            if a in self.robot:
                touch_panel |= b in self.panel
                touch_frame |= b in self.frame
        self.rows.append([bool(env.env._eval_predicate(self.place)), bool(env.env._eval_predicate(self.close)),
                          abs(float(data.qpos[self.address])) / self.scale, bool(touch_panel), bool(touch_frame),
                          *wrist.tolist(), *frame_xyz.tolist()])

    def summary(self, horizon=None):
        rows = np.array(self.rows[:horizon + 1] if horizon is not None else self.rows, dtype=float)
        placed, closed, gap, moving, stationary = rows[:, :5].T
        t = first(placed)
        valid = np.arange(len(rows)) >= t if t is not None else np.zeros(len(rows), bool)
        p = first(valid & moving.astype(bool))
        valid_joint = gap[valid]
        return dict(placed=t, closed=first(valid & closed.astype(bool)), final_placed=bool(placed[-1]),
                    final_closed=bool(closed[-1]), final_gap=float(gap[-1]), post_place_min_gap=float(valid_joint.min())
                    if len(valid_joint) else None, post_place_panel=p,
                    panel_contact_count=int(np.sum(valid & moving.astype(bool))),
                    post_place_stationary=first(valid & stationary.astype(bool)),
                    first_panel_local_hand=rows[p, 8:11].tolist() if p is not None else None)


def clean_sources(env, donors, library):
    source = labels.checked()['tasks'][str(TASK)]
    registered = {r['episode']: r for r in source['records']}
    records = {}
    with RangeFile(source['url'], byte_limit=384*1024**2) as stream, h5py.File(stream, 'r') as db:
        for donor in sorted(donors):
            ref = registered[donor]
            assert ref['split'] == 'train'
            sample = db['data'][ref['raw_demo']]
            raw = sample.attrs['model_file']
            if isinstance(raw, bytes):
                raw = raw.decode()
            env.reset_from_xml_string(labels.probe.relocated(raw, VENDOR / 'libero/libero'))
            states = sample['states'][:]
            commands = sample['actions'][1:]
            np.testing.assert_array_equal(commands, library[donor]['cmd'])
            pose = library[donor]['pose']
            trace = DoorTrace(env)
            for i, state in enumerate(states[1:]):
                obs = env.set_init_state(state)
                np.testing.assert_allclose(obs['robot0_eef_pos'], pose[i, :3], atol=.0007, rtol=0)
                trace.record(obs)
            summary = trace.summary()
            assert summary['final_placed'] and summary['final_closed']
            records[donor] = dict(raw_demo=ref['raw_demo'], registered_actions=sha(labels.ROOT/ref['source_input']),
                                  summary=summary, rows=trace.rows)
    return records


def replay(c, folder, actions_hash, success, steps, bddl, ic):
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    folder = Path(folder)
    assert sha(folder/'actions.npy') == actions_hash
    initial = torch.load(ic, map_location='cpu', weights_only=False)[c['spec']['init_state_id']]
    raw = read(folder/'raw_initial_state_guard.json')
    assert array_hash(np.asarray(initial, dtype=np.float64)) == raw['canonical_float64_sha256']
    env = ControlEnv(str(bddl), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    try:
        seed = c['spec']['policy_seed']
        np.random.seed(seed)
        torch.manual_seed(seed)
        env.seed(seed)
        env.reset()
        env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        guard = read(c['canonical_start_reference'])
        assert array_hash(np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                                obs['robot0_gripper_qpos']].astype(np.float32)) == guard['proprio_sha256']
        start = np.load(folder/'initial_sim_state.npy')
        np.testing.assert_allclose(env.get_sim_state(), start, rtol=0, atol=1e-10)
        assert array_hash(start) == guard['post_warmup_simulator_state_sha256']
        actions = np.load(folder/'actions.npy')
        assert actions.shape == (steps, 7)
        trace = DoorTrace(env)
        trace.record(obs)
        for i, action in enumerate(actions, 1):
            obs, _, done, _ = env.step(action.tolist())
            trace.record(obs)
            if done or env.check_success():
                assert i == steps
        assert bool(env.check_success()) == bool(success)
        return trace
    finally:
        env.close()


def run():
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    out = HERE / f"audit_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    registry = W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    inputs = [row for row in read(registry)['cases'] if row['case']['task_index'] == BENCH_TASK]
    cases = {i['case']['case_id']: i for i in inputs}
    assert len(cases) == 4 and {i['bank_task'] for i in inputs} == {TASK}
    native_path = ROOT/'alignment/v184_query_free_wrist_policy/development/summary.json'
    native = {r['case_id']: r for r in read(native_path)['rows']
              if r['arm'] == 'query_free_wrist_alignment' and r['case_id'] in cases}
    assert len(native) == 4
    library_proof, library = load(TASK)
    library = {row['e']: row for row in library}
    assert library_proof['names'] == ['microwave_1', 'microwave_1_heating_region', 'white_yellow_mug_1']
    name, = {row['case']['spec']['base_task_name'] for row in inputs}
    root = VENDOR/'libero/libero'
    bddl, ic = root/'bddl_files/libero_10'/f'{name}.bddl', root/'init_files/libero_10'/f'{name}.pruned_init'
    donors = {read(i['base'])['source'] for i in inputs}
    env = ControlEnv(str(bddl), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    try:
        env.seed(7)
        env.reset()
        sources = clean_sources(env, donors, library)
    finally:
        env.close()
    observations = []
    panel_cases = {}
    for cid, item in cases.items():
        path = Path(item['base'])
        base = read(path)
        control = native[cid]
        assert sha(path.parent/'metadata.json') == base['metadata']
        assert sha(control['metadata']) == control['metadata_sha256']
        trace = replay(item['case'], path.parent, base['actions'], base['success'], base['steps'], bddl, ic)
        orig = replay(item['case'], Path(control['metadata']).parent, control['executed_action_array_sha256'],
                      control['success'], control['steps'], bddl, ic)
        b = library[base['source']]
        h = b['pose'][:, :3]
        pts = np.array(base['scene_xyz'])
        path_translation = displacement(h, np.vstack([h[0], b['points']]), np.vstack([trace.rows[0][5:8], pts]))
        fixture_translation = pts[0] - b['points'][0]
        donor_contact = sources[base['source']]['summary']['post_place_panel']
        assert donor_contact is not None and donor_contact < len(h)
        mismatch = path_translation[donor_contact] - fixture_translation
        row = dict(case=cid, donor=base['source'], horizon=base['horizon'],
                   scene_source_horizon=trace.summary(base['horizon']), scene=trace.summary(), native=orig.summary(),
                   original_expert=sources[base['source']]['summary'],
                   at_original_contact_scene_minus_fixture_translation_cm=(100*mismatch).tolist(),
                   scene_actions=base['actions'], native_actions=control['executed_action_array_sha256'])
        observations.append(row)
        panel_cases[cid] = dict(scene=trace.rows, native=orig.rows)
        print(cid, row['scene_source_horizon'], 'native', row['native'], flush=True)
    write(out/'traces.json', dict(columns=['placed', 'closed', 'normalized_gap', 'door_contact', 'frame_contact',
                                         'hand_x', 'hand_y', 'hand_z', 'door_local_x', 'door_local_y', 'door_local_z'],
                                  benchmark=panel_cases, sources=sources))
    write(out/'verified.json', dict(rows=observations, assessed_cases=4, replays=8, new_policy_rollouts=0,
                                    source_donors=sorted(donors), traces=sha(out/'traces.json'),
                                    sources={str(p): sha(p) for p in
                                             (Path(__file__), HERE/'protocol.md', registry, native_path, bddl, ic)}))


if __name__ == '__main__':
    run()
