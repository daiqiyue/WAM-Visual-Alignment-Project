"""Split the existing clean readout error into held-object and receiver terms."""

import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from v291_refresh_failure_physics.replay import VENDOR
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.pre_release_geometry.control import load_events
from .measure import HERE, W, make_pose


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    out = HERE / f'error_sources_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    fit = HERE / 'late_visual_7576277/verified.json'
    fit_proof = read(fit)
    replay = W / 'placement_settle/readout_7576277/verified.json'
    model = fit.parent / 'models.json'
    assert all(sha(p) == fit_proof['evidence'][str(p)] for p in (replay, model))
    groups = read(model)['groups']
    plan = W / 'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    centers = W / 'placement_settle/bank_7574216/medians.json'
    assert sha(centers) == read(centers.parent / 'verified.json')['medians']
    center = read(centers)
    vendor = VENDOR / 'libero/libero'
    old = {(r['event'], r['arm']): r for r in read(replay)['records'] if r['bilateral']}
    output = []
    for item in read(plan)['cases']:
        case = item['case']
        cid = case['case_id']
        anchors = [e for e in fit_proof['held_events'] if e.split('/')[0] == cid]
        if not anchors:
            continue
        assert case['category'] == 'Clean'
        task = item['bank_task']
        b = Path(item['base'])
        archived = read(b)
        initial_file, action_file = (b.parent / f for f in ('initial_sim_state.npy', 'actions.npy'))
        assert sha(initial_file) == archived['initial'] and sha(action_file) == archived['actions']
        actions = np.load(action_file)
        name = case['spec']['base_task_name']
        init = vendor / 'init_files/libero_10' / f'{name}.pruned_init'
        initial = torch.load(init, map_location='cpu', weights_only=False)[case['spec']['init_state_id']]
        assert array_hash(np.asarray(initial, dtype=np.float64)) == read(b.parent / 'raw_initial_state_guard.json')['canonical_float64_sha256']
        events = {}
        for anchor in anchors:
            _, tick, subject = anchor.split('/')
            tick = int(tick)
            event, = [e for e in load_events(task)[str(archived['source'])]
                      if e['subject'] == subject and (e['release']-1)//8*8 == tick]
            events.setdefault(tick, []).append((anchor, event))

        env = ControlEnv(str(vendor / 'bddl_files/libero_10' / f'{name}.bddl'), has_renderer=False,
                         has_offscreen_renderer=False, use_camera_obs=False)
        try:
            env.seed(7)
            env.reset()
            env.set_init_state(initial)
            for _ in range(10):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            np.testing.assert_allclose(env.get_sim_state(), np.load(initial_file), rtol=0, atol=1e-10)
            assert array_hash(make_pose(obs).astype(np.float32)) == read(case['canonical_start_reference'])['proprio_sha256']
            for tick in range(max(events)+1):
                for anchor, event in events.get(tick, []):
                    med = np.array(center[str(task)]['/'.join(event['goal'])]['median_xyz'])
                    obj = position(env, event['subject'])
                    recv = position(env, event['target'])
                    est_recv = np.array(archived['scene_xyz'][int(event['role'])])
                    truth = recv+med-obj
                    recv_error = 100*(est_recv-recv)
                    pose = make_pose(obs).astype(np.float32)
                    local = Rotation.from_rotvec(pose[3:6]).inv().apply(obj-pose[:3])
                    offset = local-np.asarray(groups[f"{task}/{event['subject']}"]['anchor'])
                    min_error = 100*np.linalg.norm(np.maximum(np.abs(offset)-.03, 0))
                    arms = {}
                    for arm in ('donor', 'dino', 'late', 'late_proprio'):
                        row = old[anchor, arm]
                        np.testing.assert_allclose(100*truth, row['truth_correction_cm'], rtol=0, atol=1e-6)
                        err = np.array(row['estimated_correction_cm'])-100*truth
                        obj_error = recv_error-err
                        arms[arm] = dict(combined_cm=float(np.linalg.norm(err)),
                                         object_cm=float(np.linalg.norm(obj_error)),
                                         object_vector_cm=obj_error.tolist())
                    output.append(dict(event=anchor, receiver_cm=float(np.linalg.norm(recv_error)),
                                       receiver_vector_cm=recv_error.tolist(), arms=arms,
                                       local_grid_min_error_cm=float(min_error)))
                if tick < max(events):
                    obs, _, done, _ = env.step(actions[tick].tolist())
                    assert not done and not env.check_success()
        finally:
            env.close()
    assert set(fit_proof['held_events']) == {r['event'] for r in output} and len(output) == 10
    write(out/'verified.json', dict(rows=output, plus_inputs=0, new_policy_rollouts=0,
                                   sources={str(p):sha(p) for p in (fit,replay,model,plan,centers,Path(__file__))}))


if __name__ == '__main__':
    run()
