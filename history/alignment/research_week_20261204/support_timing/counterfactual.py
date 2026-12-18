"""Clean-only replay with fixed, targeted gripper timing counterfactuals."""

import os
from pathlib import Path
import sys

import numpy as np
from simulator_logging import prepare_simulator_logging
from v149_background_contact_replay.replay import Trace
from v291_refresh_failure_physics.replay import ROOT, VENDOR, array_hash
from research_week_20261204.scene_retrieval_alignment.full_panel import LOCK, locate, read, sha, write

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'scene_retrieval_alignment/breadth_contact_7578665/verified.json'
TARGETS = {'clean_t04_i08': 'porcelain_mug_1', 'clean_t08_i08': 'moka_pot_2'}


def replay(case, folder, commands, goal):
    import torch
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    root = VENDOR/'libero/libero'
    name = case['spec']['base_task_name']
    suite = root/'init_files/libero_10'/f'{name}.pruned_init'
    initial = torch.load(suite, map_location='cpu', weights_only=False)[case['spec']['init_state_id']]
    raw = read(folder/'raw_initial_state_guard.json')['canonical_float64_sha256']
    assert array_hash(np.asarray(initial, dtype=np.float64)) == raw
    expected = np.load(folder/'initial_sim_state.npy', allow_pickle=False)
    spec = root/'bddl_files/libero_10'/f'{name}.bddl'
    env = ControlEnv(str(spec), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    seed = case['spec']['policy_seed']
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        env.seed(seed)
        env.reset()
        env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        start = env.sim.get_state().flatten()
        np.testing.assert_allclose(start, expected, rtol=0, atol=1e-10)
        pose = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']].astype(np.float32)
        assert array_hash(pose) == read(Path(case['canonical_start_reference']))['proprio_sha256']
        track = Trace(env)
        g = track.goals.index(goal)
        subject = track.names.index(track.subject_bodies[goal[1]])
        track.record(env, None)
        for step, cmd in enumerate(commands[:520], 1):
            _, _, done, _ = env.step(cmd.tolist())
            track.record(env, bool(cmd[6] > 0))
            if done or env.check_success():
                break
        status = int(env.check_success())
        state = np.asarray([r[-1][g] for r in track.samples], dtype=bool)
        transitions = np.flatnonzero(state[1:] != state[:-1])+1
        details = [dict(step=int(k), placed=bool(state[k]), closed=track.samples[k][0],
                        finger_contacts=track.samples[k][1][subject]) for k in transitions]
        missing = [g for g, ok in zip(track.goals, track.samples[-1][-1]) if not ok]
        assert status == int(not missing)
        return dict(success=status, missing=missing, steps=step, goal_transitions=details,
                    initial_state=sha(folder/'initial_sim_state.npy'))
    finally:
        env.close()


def variants(case, start, original):
    original_openings = np.flatnonzero((original[:-1, 6]>0) & (original[1:, 6]<0))+1
    opening = int(original_openings[original_openings >= start][0])
    output = [('original', original, None)]
    if case == 'clean_t04_i08':
        step = (start+2+7)//8*8
        assert start <= step < opening and np.all(original[step:opening, 6] == 1)
        early = original.copy()
        early[step:opening, 6] = -1
        np.testing.assert_array_equal(early[:, :6], original[:, :6])
        output.append(('earlier_open', early, dict(first=step, original_opening=opening)))
    else:
        for name, sign in [('wait_open', -1), ('wait_closed', 1)]:
            hold = np.zeros((8, 7), dtype=original.dtype)
            hold[:, 6] = sign
            command = np.concatenate([original[:opening], hold, original[opening:]])
            output.append((name, command, dict(first=opening, pause=8, stationary=True)))
    return output


def main(out):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    lock = read(LOCK)
    selected = {r['case']: r for r in read(PRIOR)['rows']}
    assert set(selected) == set(TARGETS)
    records, assets = [], {}
    for case in lock['cases']:
        cid = case['case_id']
        if cid not in selected:
            continue
        assert case['suite'] == 'clean'
        trace = selected[cid]
        window, = [w for w in trace['events'] if w['goal'][1] == TARGETS[cid]]
        assert sha(Path(trace['trace'])) == trace['trace_sha256']
        prior, result = locate(case)
        old = prior.parent/'actions.npy'
        assert result['actions'] == trace['commands'] == sha(old) and result['success'] == 0
        data = np.load(old, allow_pickle=False)
        for arm, command, change in variants(cid, window['became_true'], data):
            outcome = replay(case, prior.parent, command, window['goal'])
            if arm == 'original':
                assert outcome['success'] == 0 and outcome['steps'] == result['steps']
                assert dict(step=window['lost_at'], placed=False) in [
                    {k:v for k,v in row.items() if k in ('step','placed')} for row in outcome['goal_transitions']]
            path = out/f'{cid}_{arm}.npy'
            np.save(path, command[:outcome['steps']], allow_pickle=False)
            assets[str(path)] = sha(path)
            records.append(dict(case=cid, arm=arm, target=TARGETS[cid], change=change, outcome=outcome,
                                actions=str(path), actions_sha256=sha(path), source=trace['commands']))
            print(cid, arm, outcome, flush=True)
    assert len(records) == 5
    write(out/'verified.json', dict(rows=records, assets=assets, protocol=sha(HERE/'protocol.md'),
                                   contact_source=sha(PRIOR), plus_training_inputs=0, policy_rollouts=0))


if __name__ == '__main__':
    main(Path(sys.argv[1]).absolute())
