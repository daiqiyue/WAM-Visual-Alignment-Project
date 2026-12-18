"""Cache only the uniquely action-matched demo for renderer-free CPU checks."""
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


def main():
    assert 'torch' not in sys.modules and not os.environ.get('CUDA_VISIBLE_DEVICES')
    previous = json.loads((BASE / 'transform_join_result.json').read_text())
    candidates = previous['transformed_action_candidates']; assert len(candidates) == 1
    candidate = candidates[0]; assert candidate['transform'] == 'one_minus_raw_over_two'
    episode = previous['selected_episode']; manifest = json.loads((ROOT / 'dataset_split_v3.json').read_text())
    dataset = ROOT / 'phase1/assets' / manifest['repo_id']
    table_path = dataset / f'data/chunk-000/episode_{episode["episode_index"]:06d}.parquet'
    table = pd.read_parquet(table_path)
    actions = np.stack(table['action'].to_numpy()).astype(np.float32)
    state = np.stack(table['observation.state'].to_numpy()).astype(np.float32)
    assets = (BASE / 'assets').resolve().parent / 'attempt2'; assets.mkdir(parents=True, exist_ok=True)
    path = BASE / 'candidate_arrays_result.json'; assert not path.exists()
    result = dict(status='started', CPU_job=os.environ.get('SLURM_JOB_ID'), selected_episode=episode, candidate=candidate,
        new_training_updates=0, new_rollouts=0, renderer_initialized=False,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), BASE / 'transform_join_result.json', table_path]})
    remote = None
    try:
        cached_path = assets.parent / 'attempt1/raw_actions_all50_demos.npz'
        with np.load(cached_path) as cached: raw_actions = cached[candidate['demo']].copy()
        transformed = raw_actions.copy(); transformed[:, 6] = (1 - transformed[:, 6]) / 2
        mapping = subsequence(actions, transformed, 1e-6); assert mapping is not None
        tree = json.loads((ROOT / 'alignment/v10/data_audit/assets/official_libero10_tree.json').read_text())
        selected = next(f for f in tree['files'] if f['path'] == previous['raw_path'])
        raw_schema.LIMIT = BYTE_CAP
        remote = raw_schema.Ranges(f'https://huggingface.co/datasets/{raw_schema.REPO}/resolve/{tree["revision"]}/{selected["path"]}', selected['size'])
        with h5py.File(remote, 'r') as file:
            demo = file['data'][candidate['demo']]; obs = demo['obs']
            proprio = np.concatenate([obs['ee_pos'][:], obs['ee_ori'][:], obs['gripper_states'][:]], axis=-1)
            world = demo['states'][:]; joints = obs['joint_states'][:]
            np.savez_compressed(assets / 'candidate_arrays.npz', converted_actions=actions, converted_proprio=state,
                raw_action_indices=mapping, raw_proprio=proprio, raw_joint_states=joints,
                raw_simulator_states=world, raw_original_actions=raw_actions)
            xml = demo.attrs['model_file']; xml = xml.decode() if isinstance(xml, bytes) else xml
            (assets / 'raw_model.xml').write_text(xml)
            timing, obs_errors = [], []
            for lag in [-1, 0, 1]:
                t = np.arange(len(joints)); t = t[(t + lag >= 0) & (t + lag < len(world))]
                options = []
                for column in range(world.shape[1] - 6):
                    delta = world[t + lag, column:column + 7] - joints[t]
                    options.append(dict(raw_state_offset_from_raw_obs=lag, state_column_start=column,
                        RMS=float(np.sqrt(np.mean(delta ** 2))), max_abs_error=float(np.max(np.abs(delta)))))
                timing.append(min(options, key=lambda r: r['RMS']))
                valid = (mapping + lag >= 0) & (mapping + lag < len(proprio))
                delta = state[valid] - proprio[mapping[valid] + lag]
                obs_errors.append(dict(raw_obs_offset_from_action=lag, compared_frames=int(valid.sum()),
                    per_dimension_RMS=np.sqrt(np.mean(delta ** 2, axis=0)).tolist(), per_dimension_max_abs=np.max(np.abs(delta), axis=0).tolist()))
            import av
            probes = sorted({int((len(mapping) - 1) * x) for x in [.25, .5, .75]}); images = {}
            for camera, raw_key in [('image', 'agentview_rgb'), ('wrist_image', 'eye_in_hand_rgb')]:
                video = dataset / f'videos/chunk-000/observation.images.{camera}/episode_{episode["episode_index"]:06d}.mp4'
                with av.open(str(video)) as container:
                    for i, frame in enumerate(container.decode(video=0)):
                        if i in probes: images[f'{camera}_t{i}_converted'] = frame.to_ndarray(format='rgb24')
                        if i >= max(probes): break
                for i in probes:
                    for lag in [-1, 0, 1]: images[f'{camera}_t{i}_raw_lag{lag}'] = obs[raw_key][int(mapping[i] + lag)]
            np.savez_compressed(assets / 'candidate_images.npz', **images)
            result.update(status='completed_candidate_arrays_cached_not_a_verified_state_join', asset_dir=str(assets), mapped_action_frames=len(mapping),
                action_max_abs_error=float(np.max(np.abs(actions - transformed[mapping]))),
                raw_state_joint_timing=timing, converted_vs_raw_observation_errors=obs_errors, image_probe_frames=probes,
                raw_state_to_converted_RGB_verified=False, no_raw_action_redownload=True)
    except Exception as error:
        result.update(status='failed_candidate_prefetch', error_type=type(error).__name__,
            HTTP_status=error.code if isinstance(error, urllib.error.HTTPError) else None)
    finally:
        result.update(raw_bytes_transferred=remote.transferred if remote else 0, HTTP_range_requests=remote.requests if remote else 0,
            torch_imported='torch' in sys.modules, scope='one predetermined TRAIN episode; no policy/data change')
        path.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: result.get(k) for k in ['status', 'mapped_action_frames', 'action_max_abs_error', 'raw_bytes_transferred', 'error_type']}), flush=True)


if __name__ == '__main__': main()
