"""Follow up the actual negative identity join with fixed representation tests.

The local gripper action is binary0/1; test declared raw-gripper transforms.
Action/observation offsets and raw-state timing are separate numerical checks.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import numpy as np
import pandas as pd
import h5py
from v10.data_audit import raw_schema
from .join import BASE, ROOT, BYTE_CAP, subsequence, sha

TRANSFORMS = {'identity': lambda x: x, 'one_minus_raw_over_two': lambda x: (1 - x) / 2,
              'raw_plus_one_over_two': lambda x: (x + 1) / 2, 'negative_raw': lambda x: -x}
OBS_OFFSETS = [-1, 0, 1]


def main():
    assert 'torch' not in sys.modules and not os.environ.get('CUDA_VISIBLE_DEVICES')
    previous = json.loads((BASE / 'join_result.json').read_text())
    assert previous['status'] == 'completed_no_unique_action_observation_join'
    episode = previous['selected_training_episode']
    manifest = json.loads((ROOT / 'dataset_split_v3.json').read_text())
    dataset = ROOT / 'phase1/assets' / manifest['repo_id']
    table_path = dataset / f'data/chunk-000/episode_{episode["episode_index"]:06d}.parquet'
    table = pd.read_parquet(table_path)
    actions = np.stack(table['action'].to_numpy()).astype(np.float32)
    state = np.stack(table['observation.state'].to_numpy()).astype(np.float32)
    assert np.array_equal(np.unique(actions[:, 6]), np.array([0., 1.], dtype=np.float32))
    assets = (BASE / 'assets').resolve().parent / 'attempt1'
    assets.mkdir(parents=True, exist_ok=True)
    result_path = BASE / 'transform_join_result.json'; assert not result_path.exists()
    result = dict(status='started', checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), CPU_job=os.environ.get('SLURM_JOB_ID'),
        selected_episode=episode, raw_repo=previous['raw_repo'], raw_revision=previous['raw_revision'], raw_path=previous['raw_path'],
        reason='Actual identity action scan found no match; local gripper uniquely0/1, motion and gripper are now tested separately',
        fixed_gripper_transform_names=list(TRANSFORMS), fixed_raw_observation_offsets=OBS_OFFSETS,
        new_training_updates=0, new_rollouts=0, simulator_initialized=False, current_state_rerender_verified=False,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), BASE / 'join.py', BASE / 'join_result.json', table_path,
                        ROOT / 'phase1/vendor/LIBERO/scripts/create_dataset.py']})
    remote = None
    try:
        tree = json.loads((ROOT / 'alignment/v10/data_audit/assets/official_libero10_tree.json').read_text())
        selected = next(f for f in tree['files'] if f['path'] == previous['raw_path'])
        raw_schema.LIMIT = BYTE_CAP
        remote = raw_schema.Ranges(f'https://huggingface.co/datasets/{raw_schema.REPO}/resolve/{tree["revision"]}/{selected["path"]}', selected['size'])
        with h5py.File(remote, 'r') as store:
            data = store['data']; motions, transformed, cached = [], [], {}
            for name in sorted(data, key=lambda x: int(x.split('_')[-1])):
                raw = data[name]['actions'][:].astype(np.float32); cached[name] = raw
                motion_mapping = subsequence(actions[:, :6], raw[:, :6], 1e-6)
                if motion_mapping is None: continue
                motions.append(name)
                for label, transform in TRANSFORMS.items():
                    candidate = raw.copy(); candidate[:, 6] = transform(raw[:, 6])
                    mapping = subsequence(actions, candidate, 1e-6)
                    if mapping is not None: transformed.append((name, label, candidate, mapping))
            np.savez_compressed(assets / 'raw_actions_all50_demos.npz', **cached)
            result['motion6D_candidate_demos'] = motions
            result['transformed_action_candidates'] = [dict(demo=n, transform=t) for n, t, _, _ in transformed]
            joint = []
            for name, label, raw, initial in transformed:
                demo = data[name]; obs = demo['obs']
                proprio = np.concatenate([obs['ee_pos'][:], obs['ee_ori'][:], obs['gripper_states'][:]], axis=-1).astype(np.float32)
                for offset in OBS_OFFSETS:
                    raw_i = np.arange(len(raw)); valid = (raw_i + offset >= 0) & (raw_i + offset < len(proprio)); indices = raw_i[valid]
                    # Float64 comparison avoids tolerance quantization while normalizing units.
                    target = np.concatenate([actions.astype(np.float64) / 1e-6, state.astype(np.float64) / 1e-5], axis=-1)
                    source = np.concatenate([raw[indices].astype(np.float64) / 1e-6, proprio[indices + offset].astype(np.float64) / 1e-5], axis=-1)
                    mapping = subsequence(target, source, 1.)
                    if mapping is not None: joint.append((name, label, offset, raw, proprio, indices[mapping]))
            result['joint_candidates'] = [dict(demo=n, transform=t, raw_obs_offset=o) for n, t, o, _, _, _ in joint]
            if len(joint) == 1:
                name, label, offset, raw, proprio, indices = joint[0]
                demo = data[name]; world = demo['states'][:]; joints = demo['obs/joint_states'][:]
                # Find raw-state row offset and its actual seven consecutive joint columns.
                timing = []
                for lag in [-1, 0, 1]:
                    obs_i = np.arange(len(joints)); valid = (obs_i + lag >= 0) & (obs_i + lag < len(world)); obs_i = obs_i[valid]
                    candidates = []
                    for column in range(world.shape[1] - 6):
                        delta = world[obs_i + lag, column:column + 7] - joints[obs_i]
                        candidates.append(dict(state_column_start=column, raw_state_offset_from_raw_obs=lag,
                            joint_RMS_error=float(np.sqrt(np.mean(delta ** 2))), joint_max_abs_error=float(np.max(np.abs(delta)))))
                    timing.append(min(candidates, key=lambda x: x['joint_RMS_error']))
                result.update(status='completed_unique_transformed_action_observation_join_render_unverified', selected_raw_demo=name,
                    gripper_transform=label, raw_observation_offset_from_raw_action=offset, mapped_frames=len(indices),
                    action_max_abs_error=float(np.max(np.abs(actions - raw[indices]))),
                    observation_max_abs_error=float(np.max(np.abs(state - proprio[indices + offset]))),
                    raw_action_indices=indices.tolist(), raw_observation_indices=(indices + offset).tolist(),
                    raw_state_joint_timing_checks=timing,
                    best_raw_state_joint_timing=min(timing, key=lambda x: x['joint_RMS_error']))
                np.savez_compressed(assets / 'joined_episode_and_timing.npz', converted_actions=actions, converted_proprio=state,
                    raw_action_indices=indices, raw_observation_indices=indices + offset, raw_transformed_actions=raw,
                    raw_proprio=proprio, raw_joint_states=joints, raw_simulator_states=world)
                xml = demo.attrs.get('model_file')
                if isinstance(xml, bytes): xml = xml.decode()
                if isinstance(xml, str): (assets / 'raw_model.xml').write_text(xml)
                # Fixed three time points and both cameras, with predeclared flips.
                import av, cv2
                probes = sorted({int((len(indices) - 1) * x) for x in [.25, .5, .75]})
                checks, images = [], {}
                for camera, raw_key in [('image', 'agentview_rgb'), ('wrist_image', 'eye_in_hand_rgb')]:
                    video = dataset / f'videos/chunk-000/observation.images.{camera}/episode_{episode["episode_index"]:06d}.mp4'
                    decoded = {}
                    with av.open(str(video)) as container:
                        for i, frame in enumerate(container.decode(video=0)):
                            if i in probes: decoded[i] = frame.to_ndarray(format='rgb24')
                            if i >= max(probes): break
                    for i in probes:
                        raw_frame = int(indices[i] + offset); image = demo['obs'][raw_key][raw_frame]; converted = decoded[i]
                        scores = []
                        for flip, value in [('identity', image), ('vertical', image[::-1]), ('horizontal', image[:, ::-1]), ('both', image[::-1, ::-1])]:
                            resized = cv2.resize(value, (converted.shape[1], converted.shape[0]), interpolation=cv2.INTER_LINEAR)
                            scores.append(dict(flip=flip, MAE=float(np.abs(converted.astype(np.float32) - resized.astype(np.float32)).mean())))
                        checks.append(dict(camera=camera, converted_frame=i, raw_observation_frame=raw_frame, raw_shape=list(image.shape),
                            converted_shape=list(converted.shape), all_predeclared_metrics=scores, best=min(scores, key=lambda x: x['MAE'])))
                        images[f'{camera}_{i}_raw'] = image; images[f'{camera}_{i}_converted'] = converted
                    result['source_sha256'][str(video.relative_to(ROOT))] = sha(video)
                np.savez_compressed(assets / 'fixed_six_image_pairs.npz', **images)
                result['fixed_image_checks'] = checks
                result['joined_asset'] = str(assets / 'joined_episode_and_timing.npz')
            else:
                result['status'] = 'completed_no_unique_transformed_join'
    except Exception as error:
        result.update(status='failed_bounded_transform_probe', error_type=type(error).__name__,
            HTTP_status=error.code if isinstance(error, urllib.error.HTTPError) else None)
    finally:
        result.update(raw_bytes_transferred=remote.transferred if remote else 0, HTTP_range_requests=remote.requests if remote else 0,
            torch_imported='torch' in sys.modules, note='Offline train-episode provenance only; no policy protocol/action normalization modified, no new training pair admitted without clean-render verification.')
        result_path.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: result.get(k) for k in ['status', 'motion6D_candidate_demos', 'transformed_action_candidates', 'joint_candidates',
            'action_max_abs_error', 'observation_max_abs_error', 'best_raw_state_joint_timing', 'raw_bytes_transferred', 'error_type', 'HTTP_status']}), flush=True)


if __name__ == '__main__': main()
