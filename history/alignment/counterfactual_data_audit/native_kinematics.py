"""Pure CPU MuJoCo forward kinematics; never create a renderer or step policy."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from .join import BASE, ROOT, sha


def main():
    assert os.environ.get('MUJOCO_GL') == 'disable' and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert 'torch' not in sys.modules
    previous = json.loads((BASE / 'candidate_arrays_result.json').read_text())
    assert previous['status'] == 'completed_candidate_arrays_cached_not_a_verified_state_join'
    assets = Path(previous['asset_dir']); target = BASE / 'native_kinematics_result.json'; assert not target.exists()
    result = dict(status='started', CPU_job=os.environ.get('SLURM_JOB_ID'), renderer_initialized=False,
        physics_time_stepped=False, new_rollouts=0, new_training_updates=0,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), BASE / 'candidate_arrays_result.json']})
    try:
        robot_assets = Path(importlib.util.find_spec('robosuite').origin).parent
        libero_assets = ROOT / 'phase1/vendor/LIBERO/libero/libero/assets'
        xml = ET.fromstring((assets / 'raw_model.xml').read_text()); patched, missing = [], []
        for element in xml.iter():
            value = element.get('file')
            if not value: continue
            parts = Path(value).parts; candidate = None
            if 'robosuite' in parts:
                at = max(i for i, p in enumerate(parts) if p == 'robosuite'); candidate = robot_assets.joinpath(*parts[at + 1:])
            elif 'assets' in parts:
                at = max(i for i, p in enumerate(parts) if p == 'assets'); candidate = libero_assets.joinpath(*parts[at + 1:])
            if candidate is None or not candidate.is_file():
                missing.append(Path(value).name); continue
            element.set('file', str(candidate)); patched.append(str(candidate))
        result['asset_files_rebased'] = len(patched); result['missing_asset_basenames'] = sorted(set(missing))
        assert not missing, 'Unresolved declared public model assets'
        import mujoco
        from scipy.spatial.transform import Rotation
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode')); data = mujoco.MjData(model)
        result['mujoco_version'] = mujoco.__version__; result['model_nq_nv'] = [model.nq, model.nv]
        sites = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(model.nsite)]
        result['grip_site_names'] = [n for n in sites if n and 'grip_site' in n]
        assert 'gripper0_grip_site' in sites
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'gripper0_grip_site')
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot0_right_hand'); assert body >= 0
        result['native_orientation_frame'] = 'robot0_right_hand body_xmat, per installed single_arm.eef_quat sensor'
        result['source_sha256']['phase1/envs/models/lib/python3.10/site-packages/robosuite/robots/single_arm.py'] = sha(ROOT / 'phase1/envs/models/lib/python3.10/site-packages/robosuite/robots/single_arm.py')
        joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
        fingers = sorted(n for n in joint_names if n and 'finger_joint' in n)
        assert len(fingers) == 2
        finger_indices = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in fingers]
        with np.load(assets / 'candidate_arrays.npz') as values:
            world = values['raw_simulator_states']; state = values['converted_proprio']; indices = values['raw_action_indices']; raw_observation = values['raw_proprio']
        assert world.shape[1] == 1 + model.nq + model.nv
        predicted, rotations = [], []
        for flat in world:
            data.time = flat[0]; data.qpos[:] = flat[1:1 + model.nq]; data.qvel[:] = flat[1 + model.nq:]
            mujoco.mj_forward(model, data)
            matrix = data.xmat[body].reshape(3, 3).copy(); rotations.append(matrix)
            predicted.append(np.concatenate([data.site_xpos[site].copy(), Rotation.from_matrix(matrix).as_rotvec(), data.qpos[finger_indices].copy()]))
        predicted = np.asarray(predicted); rotations = np.asarray(rotations)
        # Positive control: original raw obs[j] is after action[j], exactly as
        # confirmed by joint qpos == raw states[j+1]. It tests our CPU FK frame.
        n = min(len(raw_observation), len(world) - 1)
        pdelta = predicted[1:n+1, :3] - raw_observation[:n, :3]
        rdelta = (Rotation.from_matrix(rotations[1:n+1]).inv() * Rotation.from_rotvec(raw_observation[:n, 3:6])).magnitude()
        gdelta = predicted[1:n+1, 6:] - raw_observation[:n, 6:]
        result['native_raw_observation_positive_control'] = dict(frames=n,
            raw_world_state_offset_from_raw_observation=1,
            position_max_m=float(np.max(np.abs(pdelta))), orientation_max_rad=float(rdelta.max()),
            finger_max_abs_m=float(np.max(np.abs(gdelta))),
            passed=bool(np.max(np.abs(pdelta)) < 1e-8 and rdelta.max() < 1e-7 and np.max(np.abs(gdelta)) < 1e-8))

        metrics = []
        for lag in [-1, 0, 1]:
            valid = (indices + lag >= 0) & (indices + lag < len(world)); pick = indices[valid] + lag
            position = np.linalg.norm(predicted[pick, :3] - state[valid, :3], axis=1)
            rotation = (Rotation.from_matrix(rotations[pick]).inv() * Rotation.from_rotvec(state[valid, 3:6])).magnitude()
            finger = np.abs(predicted[pick, 6:] - state[valid, 6:])
            metrics.append(dict(raw_world_state_offset_from_raw_action=lag, frames=int(valid.sum()),
                position_RMS_m=float(np.sqrt(np.mean(position ** 2))), position_max_m=float(position.max()),
                orientation_RMS_rad=float(np.sqrt(np.mean(rotation ** 2))), orientation_max_rad=float(rotation.max()),
                finger_max_abs_m=float(finger.max()), all_compared_proprio_physically_matches=bool(position.max() < 1e-5 and rotation.max() < 1e-4 and finger.max() < 1e-5)))
        np.savez_compressed(assets / 'CPU_native_forward_kinematics.npz', raw_state_predicted_proprio=predicted, raw_state_site_rotations=rotations)
        result.update(status='completed_renderer_free_kinematics_checks', timing_metrics=metrics,
            exact_proprio_candidate_offsets=[m['raw_world_state_offset_from_raw_action'] for m in metrics if m['all_compared_proprio_physically_matches']],
            clean_RGB_rerender_verified=False,
            note='Matching robot kinematics alone does not prove object-state/RGB correspondence or admit a counterfactual training pair.')
    except Exception as error:
        result.update(status='failed_CPU_forward_kinematics_check', error_type=type(error).__name__)
        # No HTTP calls occur here; a short local model error contains no signed URL.
        result['local_error'] = str(error)[:1000]
    finally:
        result['torch_imported'] = 'torch' in sys.modules
        target.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
