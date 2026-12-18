"""Isolate the initial microwave hinge angle with the archived wrist commands."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np
import torch

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage.mine import VENDOR, predicates
from .audit import DoorTrace, HERE, W


def run(audit):
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    out = HERE/f"angle_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    verification = read(audit/'verified.json')
    assert sha(audit/'traces.json') == verification['traces']
    assert all(sha(p) == h for p, h in verification['sources'].items())
    selected, = (r for r in verification['rows'] if r['case'].startswith('clean_'))
    cid = selected['case']
    traces = read(audit/'traces.json')
    donor = traces['sources'][str(selected['donor'])]
    at = ((donor['summary']['post_place_panel']-32)//8)*8
    expected = np.asarray(traces['benchmark'][cid]['scene'])
    assert expected[at, 0] and not expected[at, 1] and expected[at, 2] > .25 and not expected[at, 3]
    want = float(donor['rows'][at][2])
    assert donor['rows'][at][0] and not donor['rows'][at][1] and want > .25
    plan = read(W/'grasp_aware_retrieval/direct_plan_7573692/plan.json')
    item, = (r for r in plan['cases'] if r['case']['case_id'] == cid)
    case = item['case']
    folder = Path(item['base']).parent
    spec = case['spec']
    name = spec['base_task_name']
    root = VENDOR/'libero/libero'
    initial = torch.load(root/'init_files/libero_10'/f'{name}.pruned_init', map_location='cpu',
                         weights_only=False)[spec['init_state_id']]
    assert array_hash(np.asarray(initial, dtype=np.float64)) == read(folder/'raw_initial_state_guard.json')['canonical_float64_sha256']
    start = np.load(folder/'initial_sim_state.npy')
    assert sha(folder/'actions.npy') == selected['scene_actions']
    commands = np.load(folder/'actions.npy')
    results = {}
    for arm in ('uninterrupted', 'same_angle', 'donor_angle'):
        env = ControlEnv(str(root/'bddl_files/libero_10'/f'{name}.bddl'), has_renderer=False,
                         has_offscreen_renderer=False, use_camera_obs=False)
        try:
            seed = spec['policy_seed']
            np.random.seed(seed)
            torch.manual_seed(seed)
            env.seed(seed)
            env.reset()
            env.set_init_state(initial)
            for _ in range(10):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            guard = read(case['canonical_start_reference'])
            np.testing.assert_allclose(env.get_sim_state(), start, atol=1e-10, rtol=0)
            assert array_hash(np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                                    obs['robot0_gripper_qpos']].astype(np.float32)) == guard['proprio_sha256']
            trace = DoorTrace(env)
            trace.record(obs)
            reset = None
            for k, cmd in enumerate(commands):
                if k == at and arm != 'uninterrupted':
                    sim = env.sim
                    _, _, joint, address, scale = predicates(env)
                    jid = sim.model.joint_name2id(joint)
                    depth = int(sim.model.jnt_dofadr[jid])
                    assert int(sim.model.jnt_type[jid]) == 3
                    data = sim.data
                    before = (data.qpos.copy(), data.qvel.copy(), data.ctrl.copy())
                    assert data.qpos[address] < 0. and abs(data.qpos[address])/scale == expected[k, 2]
                    panel = trace.panel
                    if arm == 'donor_angle':
                        data.qpos[address] = -want*scale
                        data.qvel[depth] = 0.
                    sim.forward()
                    np.testing.assert_array_equal(np.delete(data.qpos, address), np.delete(before[0], address))
                    np.testing.assert_array_equal(np.delete(data.qvel, depth), np.delete(before[1], depth))
                    np.testing.assert_array_equal(data.ctrl, before[2])
                    external = []
                    for i in range(data.ncon):
                        contact = data.contact[i]
                        other = contact.geom2 if contact.geom1 in panel else contact.geom1
                        involves_door = contact.geom1 in panel or contact.geom2 in panel
                        fixture = panel | trace.frame
                        if involves_door and other not in fixture:
                            external.append(float(contact.dist))
                    assert min(external, default=0.) >= -.001, ('external penetration', arm, external)
                    assert env.env._eval_predicate(trace.place) and not env.env._eval_predicate(trace.close)
                    reset = dict(step=k, position_rad_before=float(before[0][address]),
                                 position_rad_after=float(data.qpos[address]),
                                 normalized_after=abs(float(data.qpos[address]))/scale,
                                 minimum_external_contact_gap=min(external, default=None))
                obs, _, done, _ = env.step(cmd.tolist())
                trace.record(obs)
                if done or env.check_success():
                    break
            summary = trace.summary()
            check = np.asarray(trace.rows)
            if arm == 'donor_angle':
                np.testing.assert_allclose(check[:at+1], expected[:at+1], atol=1e-11, rtol=0)
            else:
                np.testing.assert_allclose(check, expected, atol=1e-9, rtol=0)
            results[arm] = dict(summary=summary, intervention=reset, success=bool(env.check_success()),
                                commands_used=k+1, rows=trace.rows)
            print(arm, summary, reset, flush=True)
        finally:
            env.close()
    write(out/'verified.json', dict(case=cid, donor=selected['donor'], intervention_step=at,
                                    original_actions_sha256=selected['scene_actions'], new_policy_rollouts=0,
                                    purpose='privileged simulator intervention on a single clean dev start',
                                    audit_sha256=sha(audit/'verified.json'), protocol=sha(HERE/'angle_protocol.md'),
                                    arms=results))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('audit', type=Path)
    run(cli.parse_args().audit)
