"""One deterministic train episode: bounded raw-action/observation frame join.

No renderer, torch, policy inference, training or case-success selection.
Pinned original HDF5 is accessed through the existing anonymous range reader.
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

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
BYTE_CAP = 64 * 1024 ** 2


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def subsequence(converted, raw, tolerance):
    """Strictly increasing raw indices, all converted dimensions must agree."""
    cursor = 0; mapping = []
    for row in converted:
        eligible = np.flatnonzero(np.max(np.abs(raw[cursor:] - row), axis=1) <= tolerance)
        if not len(eligible): return None
        index = cursor + int(eligible[0]); mapping.append(index); cursor = index + 1
    return np.asarray(mapping, dtype=np.int64)


def main():
    assert 'torch' not in sys.modules and not os.environ.get('CUDA_VISIBLE_DEVICES')
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    assets = Path(config['assets_root']) / 'data_provenance/background_counterfactual_join_20261108/attempt0'
    assets.mkdir(parents=True, exist_ok=True)
    alias = BASE / 'assets'
    if not alias.exists(): alias.symlink_to(assets, target_is_directory=True)
    assert alias.resolve() == assets
    target = BASE / 'join_result.json'; assert not target.exists()
    old = ROOT / 'alignment/v10/data_audit/raw_schema_result.json'
    prior = json.loads(old.read_text())
    tree_path = ROOT / 'alignment/v10/data_audit/assets/official_libero10_tree.json'
    tree = json.loads(tree_path.read_text()); assert tree['revision'] == prior['revision']
    selected = sorted(tree['files'], key=lambda r: r['path'])[0]
    assert selected['path'] == prior['selected_path']
    manifest_path = ROOT / 'dataset_split_v3.json'; manifest = json.loads(manifest_path.read_text())
    raw_stem = Path(selected['path']).stem.lower()
    eligible = [r for r in manifest['episodes'] if r['split'] == 'train' and r['length'] >= 9
                and raw_stem.endswith(r['instruction'].lower().replace(' ', '_') + '_demo')]
    assert eligible, 'Match task by instruction, never assume dataset/evaluator numeric IDs agree'
    episode = min(eligible, key=lambda r: r['episode_index'])
    dataset = ROOT / 'phase1/assets' / manifest['repo_id']
    parquet = dataset / f'data/chunk-000/episode_{episode["episode_index"]:06d}.parquet'
    table = pd.read_parquet(parquet)
    action = np.stack(table['action'].to_numpy()).astype(np.float32)
    state = np.stack(table['observation.state'].to_numpy()).astype(np.float32)
    assert action.shape == (episode['length'], 7) and state.shape == (episode['length'], 8)
    result = dict(status='started', checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        CPU_job=os.environ.get('SLURM_JOB_ID'), raw_repo=raw_schema.REPO, raw_revision=tree['revision'],
        raw_path=selected['path'], selection='same lexicographically first raw file as v10; lowest eligible TRAIN episode matching instruction',
        selected_training_episode=episode, action_tolerance=1e-6, observation_tolerance=1e-5,
        raw_byte_cap=BYTE_CAP, new_training_updates=0, new_rollouts=0, renderer_initialized=False,
        CUDA_initialized=False, raw_simulator_state_to_RGB_timing_verified=False,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), Path(raw_schema.__file__), old, tree_path, manifest_path, parquet]})
    remote = None
    try:
        # Only this process's reader cap changes. The original source/report stay untouched.
        raw_schema.LIMIT = BYTE_CAP
        url = f'https://huggingface.co/datasets/{raw_schema.REPO}/resolve/{tree["revision"]}/{selected["path"]}'
        remote = raw_schema.Ranges(url, selected['size'])
        candidates, scans = [], []
        with h5py.File(remote, 'r') as file:
            data = file['data']
            for demo_name in sorted(data, key=lambda name: int(name.split('_')[-1])):
                raw_action = data[demo_name]['actions'][:].astype(np.float32)
                mapping = subsequence(action, raw_action, 1e-6)
                scans.append(dict(demo=demo_name, raw_frames=len(raw_action), full_action_subsequence=mapping is not None))
                if mapping is not None: candidates.append((demo_name, raw_action, mapping))
            result['action_scan'] = scans
            result['action_candidate_demos'] = [r[0] for r in candidates]
            joint = []
            for demo_name, raw_action, initial_mapping in candidates:
                demo = data[demo_name]; obs = demo['obs']
                raw_state = np.concatenate([obs['ee_pos'][:], obs['ee_ori'][:], obs['gripper_states'][:]], axis=-1).astype(np.float32)
                # Convert the observation tolerance to the same normalized joint criterion.
                mapping = subsequence(np.concatenate([action / 1e-6, state / 1e-5], axis=-1),
                                      np.concatenate([raw_action / 1e-6, raw_state / 1e-5], axis=-1), 1.)
                if mapping is not None: joint.append((demo_name, raw_action, raw_state, mapping))
            result['joint_action_observation_candidate_demos'] = [r[0] for r in joint]
            if len(joint) == 1:
                demo_name, raw_action, raw_state, mapping = joint[0]
                demo = data[demo_name]; simulator_states = demo['states'][:]
                result.update(status='completed_unique_action_observation_join_render_unverified', selected_raw_demo=demo_name,
                    mapped_frames=len(mapping), raw_frame_count=len(raw_action), strict_monotonic=bool(np.all(np.diff(mapping) > 0)),
                    action_max_abs_error=float(np.max(np.abs(action - raw_action[mapping]))),
                    observation_max_abs_error=float(np.max(np.abs(state - raw_state[mapping]))),
                    raw_frame_indices=mapping.tolist(), raw_state_dim=int(simulator_states.shape[1]),
                    initial_raw_frame=int(mapping[0]), final_raw_frame=int(mapping[-1]))
                np.savez_compressed(assets / 'joined_training_episode.npz', converted_actions=action,
                    converted_proprio=state, raw_indices=mapping, raw_actions=raw_action, raw_proprio=raw_state,
                    raw_simulator_states=simulator_states)
                xml = demo.attrs.get('model_file')
                if isinstance(xml, bytes): xml = xml.decode()
                if isinstance(xml, str): (assets / 'raw_model.xml').write_text(xml)
                result['joined_asset'] = str(assets / 'joined_training_episode.npz')
                # Pre-fixed quarter/middle/three-quarter image checks, not policy-selected.
                import av, cv2
                probes = sorted({int((len(mapping) - 1) * x) for x in [.25, .5, .75]})
                image_checks = []
                for camera, raw_key in [('image', 'agentview_rgb'), ('wrist_image', 'eye_in_hand_rgb')]:
                    video = dataset / f'videos/chunk-000/observation.images.{camera}/episode_{episode["episode_index"]:06d}.mp4'
                    decoded = {}
                    with av.open(str(video)) as container:
                        for i, frame in enumerate(container.decode(video=0)):
                            if i in probes: decoded[i] = frame.to_ndarray(format='rgb24')
                            if i >= max(probes): break
                    for i in probes:
                        raw_image = demo['obs'][raw_key][int(mapping[i])]
                        local_image = decoded[i]; alternatives = []
                        for flip, value in [('identity', raw_image), ('vertical', raw_image[::-1]), ('horizontal', raw_image[:, ::-1]), ('both', raw_image[::-1, ::-1])]:
                            resized = cv2.resize(value, (local_image.shape[1], local_image.shape[0]), interpolation=cv2.INTER_LINEAR)
                            alternatives.append(dict(transform=flip, mean_abs_error=float(np.abs(resized.astype(np.float32) - local_image.astype(np.float32)).mean())))
                        image_checks.append(dict(camera=camera, converted_frame=i, raw_frame=int(mapping[i]), raw_shape=list(raw_image.shape),
                            converted_shape=list(local_image.shape), predeclared_flip_metrics=alternatives,
                            best_transform=min(alternatives, key=lambda r: r['mean_abs_error'])))
                    result['source_sha256'][str(video.relative_to(ROOT))] = sha(video)
                result['fixed_image_checks'] = image_checks
            else:
                result['status'] = 'completed_no_unique_action_observation_join'
    except Exception as error:
        # Never print/serialize HTTP redirect URLs, headers, or credential-bearing errors.
        result.update(status='failed_bounded_join_probe', error_type=type(error).__name__,
                      HTTP_status=error.code if isinstance(error, urllib.error.HTTPError) else None)
    finally:
        result.update(raw_bytes_transferred=remote.transferred if remote else 0,
            HTTP_range_requests=remote.requests if remote else 0, torch_imported='torch' in sys.modules,
            note='One training episode/file only. Action/proprio join does not verify raw simulator-state timing or clean rerender. Live v12 policy/data/protocol unchanged.')
        target.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: result.get(k) for k in ['status', 'selected_raw_demo', 'mapped_frames', 'action_max_abs_error',
            'observation_max_abs_error', 'raw_bytes_transferred', 'HTTP_range_requests', 'error_type', 'HTTP_status']}), flush=True)


if __name__ == '__main__': main()
