import argparse
import hashlib
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .common import HERE, gate, read, sha, write_new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    args = parser.parse_args()
    plan = gate()
    case = next(c for c in plan['cases'] if c['id'] == args.case)
    assert os.environ.get('SLURM_JOB_ID') and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    out = HERE / 'outputs' / case['setting'] / case['case_id']
    out.mkdir(parents=True, exist_ok=False)
    result = dict(state='running_CPU_command_replay', case=case, CPU_job=os.environ['SLURM_JOB_ID'],
                  plan_sha256=plan['identity_sha256'], new_policy_calls=0, new_training_updates=0,
                  new_GPU_jobs=0, new_independent_policy_trials=0)
    env = None
    started = time.monotonic()
    try:
        sys.path.insert(0, case['vendor'])
        os.environ['LIBERO_CONFIG_PATH'] = str(HERE.parents[1] / ('phase1/configs/libero' if case['suite'] == 'clean' else 'alignment/configs/libero_plus'))
        import torch
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.transform_utils import quat2axisangle
        from v24.replay_clean_qualification6.full_data import snapshot, exact_snapshot
        torch.set_num_threads(1)
        assert not torch.cuda.is_initialized()
        random.seed(7); np.random.seed(7); torch.manual_seed(7)
        env = ControlEnv(bddl_file_name=case['bddl'], use_camera_obs=False,
                         has_renderer=False, has_offscreen_renderer=False,
                         camera_heights=256, camera_widths=256)
        assert not env.env.has_renderer and not env.env.has_offscreen_renderer
        assert getattr(env.sim, '_render_context_offscreen', None) is None
        env.seed(7); env.reset()
        initial = torch.load(case['initial_file'], map_location='cpu', weights_only=False)
        obs = env.set_init_state(initial[case['init_state_id']])
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        source = Path(case['source'])
        expected_state = np.load(source / 'initial_sim_state.npy', allow_pickle=False)
        actual_state = env.get_sim_state()
        if not np.array_equal(actual_state, expected_state):
            np.savez_compressed(out / 'initial_mismatch.npz', actual=actual_state, expected=expected_state)
            raise AssertionError('No-render initial state is not bitwise historical state')
        proprio = np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']]).astype(np.float32)
        assert hashlib.sha256(proprio.tobytes()).hexdigest() == read(source / 'first_input.json')['proprio_sha256']
        result['initial_physics_and_proprio_exact'] = True
        commands = np.load(source / 'actions.npy', allow_pickle=False)
        reference = None
        if case['reference']:
            with np.load(case['reference'], allow_pickle=False) as f:
                reference = f['states'].copy()
                assert np.array_equal(f['actions'], commands)
            assert np.array_equal(reference[0], actual_state)
        goals = env.env.parsed_problem['goal_state']
        names = sorted({name for goal in goals for name in goal[1:] if name in env.env.objects_dict})
        assert names and goals
        states, goal_values, objects, grasps, eefs, grippers = [], [], [], [], [], []
        raw_data = env.sim.data._data

        def capture(observation):
            before = snapshot(raw_data)
            nrng, prng, trng = np.random.get_state(), random.getstate(), torch.get_rng_state()
            predicates = np.array([bool(env.env._eval_predicate(goal)) for goal in goals], dtype=bool)
            assert bool(predicates.all()) == bool(env.check_success())
            positions = np.stack([env.sim.data.body_xpos[env.env.obj_body_id[name]].copy() for name in names])
            contact = np.array([env.env._check_grasp(env.env.robots[0].gripper, env.env.get_object(name).contact_geoms) for name in names], dtype=bool)
            assert exact_snapshot(raw_data, before), 'Diagnostic changed physical cached fields'
            after = np.random.get_state()
            assert nrng[0] == after[0] and np.array_equal(nrng[1], after[1]) and nrng[2:] == after[2:]
            assert prng == random.getstate() and torch.equal(trng, torch.get_rng_state())
            states.append(env.get_sim_state().copy()); goal_values.append(predicates)
            objects.append(positions); grasps.append(contact)
            eefs.append(np.array(observation['robot0_eef_pos'], copy=True))
            grippers.append(np.array(observation['robot0_gripper_qpos'], copy=True))

        capture(obs)
        done = success = False
        for step, command in enumerate(commands):
            # This array already contains the historical binary gripper command.
            obs, _, done, _ = env.step(command.tolist())
            state = env.get_sim_state()
            if reference is not None and not np.array_equal(reference[step + 1], state):
                np.savez_compressed(out / 'state_mismatch.npz', step=step+1, actual=state, expected=reference[step+1])
                raise AssertionError('No-render reference state mismatch at step ' + str(step+1))
            capture(obs)
            success = bool(env.check_success())
            if done or success:
                assert step + 1 == len(commands), 'Replay terminated before recorded step'
                break
        assert len(states) == case['steps'] + 1 and success == case['success']
        expected_reason = read(source / 'metadata.json')['termination_reason']
        reason = 'simulator_success' if success else ('simulator_done' if done else '520_step_limit')
        assert reason == expected_reason
        assert not torch.cuda.is_initialized() and getattr(env.sim, '_render_context_offscreen', None) is None
        obj = np.stack(objects); eef = np.stack(eefs); grasp = np.stack(grasps); goal = np.stack(goal_values)
        goal_summary = []
        for index, spec in enumerate(goals):
            values = goal[:, index]; truth = np.flatnonzero(values)
            goal_summary.append(dict(goal=spec, initial=bool(values[0]), final=bool(values[-1]), ever=bool(values.any()),
                first_true_step=int(truth[0]) if len(truth) else None, last_true_step=int(truth[-1]) if len(truth) else None,
                false_to_true_steps=(np.flatnonzero(~values[:-1] & values[1:])+1).tolist(),
                true_to_false_steps=(np.flatnonzero(values[:-1] & ~values[1:])+1).tolist()))
        object_summary = []
        for index, name in enumerate(names):
            hits = np.flatnonzero(grasp[:, index]); distance = np.linalg.norm(obj[:, index]-eef, axis=1)
            object_summary.append(dict(name=name, first_both_fingerpad_contact_step=int(hits[0]) if len(hits) else None,
                contact_steps=int(len(hits)), min_eef_body_origin_distance_m=float(distance.min()),
                max_body_z_above_initial_m=float((obj[:, index, 2]-obj[0, index, 2]).max())))
        arrays = out / 'phase_arrays.npz'
        np.savez_compressed(arrays, states=np.stack(states), goals=goal, object_positions=obj,
                            both_fingerpad_contact=grasp, eef_positions=eef, gripper_qpos=np.stack(grippers))
        result.update(state='completed_CPU_saved_command_replay', steps=len(commands), original_outcome_exact=True,
            success=success, termination_reason=reason, all_reference_states_exact=reference is not None,
            reference_states_checked=len(states) if reference is not None else 0,
            all_metric_captures_cached_physics_and_RNG_unchanged=True, camera_render_context_created=False,
            CUDA_initialized=False, goals=goal_summary, objects=object_summary,
            arrays=str(arrays.resolve()), arrays_sha256=sha(arrays))
        print({k: v for k, v in result.items() if k not in ['case', 'goals', 'objects']}, flush=True)
    except Exception:
        result.update(state='failed_CPU_replay', error=traceback.format_exc())
        raise
    finally:
        result['seconds'] = time.monotonic() - started
        write_new(out / 'result.json', result)
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
