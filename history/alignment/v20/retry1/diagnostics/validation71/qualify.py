"""Qualify all held-out episodes; no model or renderer import, no training."""
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    assert not (HERE / 'qualification.json').exists()
    import numpy as np
    import pandas as pd
    split_path = ROOT / 'dataset_split_v3.json'
    raw_path = ROOT / 'alignment/background_data_qualification/evidence/summary.json'
    cache_path = ROOT / 'alignment/v14/paired_data/render_audit.json'
    old_windows_path = ROOT / 'alignment/v14/paired_data/plan.json'
    old_labels_path = ROOT / 'alignment/v14/paired_data/label_verification.json'
    stats_path = ROOT / 'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero/dataset_statistics.json'
    storage_path = ROOT / 'alignment/v6/storage.json'
    split, raw, cache = read(split_path), read(raw_path), read(cache_path)
    assert raw['status'] == 'completed_all10_data_qualification'
    assert cache['status'] == 'completed_training_image_cache_audit'
    train = {e['episode_index'] for e in split['episodes'] if e['split'] == 'train' and e['length'] >= 9}
    episodes = sorted([e for e in split['episodes'] if e['split'] == 'validation' and e['length'] >= 9],
                      key=lambda e: (e['task_index'], e['episode_index']))
    assert len(train) == 308 and len(episodes) == 71
    assert train.isdisjoint(e['episode_index'] for e in episodes)
    raw_by_episode = {r['episode_index']: r for r in raw['rows']}
    old_windows = {w['key']: w for w in read(old_windows_path)['windows'] if w['split'] == 'validation'}
    assert len(old_windows) == 20
    cached_episodes = {r['episode_index'] for r in cache['rows']}
    old_labels = read(old_labels_path)
    with np.load(old_labels['arrays_path']) as values:
        previous = {str(k): {name: values[name][i].copy() for name in ['actions', 'action_mask', 'future_valid']}
                    for i, k in enumerate(values['keys'])}
    stats = read(stats_path)['franka']['action']
    lo, hi = np.asarray(stats['min']), np.asarray(stats['max'])
    norm_mask = np.asarray(stats.get('mask', np.ones(len(lo), dtype=bool)))
    sources = {str(p.relative_to(ROOT)): sha(p) for p in
               [Path(__file__), split_path, raw_path, cache_path, old_windows_path,
                old_labels_path, stats_path, storage_path]}
    windows, labels, masks, future_masks = [], [], [], []
    overlap_checks, missing_episodes = 0, []
    for episode in episodes:
        index = episode['episode_index']
        r = raw_by_episode[index]
        assert r['split'] == 'validation' and r['fixed_timing_pass']
        assert r['instruction'].lower().strip() == episode['instruction'].lower().strip()
        assert sha(r['arrays_path']) == r['arrays_sha256'] and sha(r['XML_path']) == r['XML_sha256']
        table_path = ROOT / 'phase1/assets' / split['repo_id'] / f'data/chunk-000/episode_{index:06d}.parquet'
        table = pd.read_parquet(table_path, columns=['action'])
        actions = np.stack(table['action'].to_numpy()).astype(np.float32)
        assert len(actions) == episode['length']
        with np.load(r['arrays_path']) as values:
            raw_actions = values['raw_original_actions']
            mapping = values['converted_to_raw_action_indices']
            states = values['raw_simulator_states']
            assert len(mapping) == len(actions) and states.ndim == 2
            assert np.isfinite(states).all() and np.all((mapping >= 0) & (mapping < len(states)))
            converted = raw_actions[mapping].astype(np.float32)
            converted[:, 6] = (1 - converted[:, 6]) / 2
            assert np.array_equal(actions, converted)
        if index not in cached_episodes:
            missing_episodes.append(index)
        for branch, fraction in enumerate([.25, .75]):
            frame = int((len(actions) - 1) * fraction)
            key = f'episode{index}:frame{frame}'
            future_indices = np.minimum(frame + np.array([0, 2, 4, 6, 8]), len(actions) - 1)
            action_indices = np.minimum(frame + np.arange(8), len(actions) - 1)
            selected = actions[action_indices]
            normalized = np.where(norm_mask, 2 * (selected - lo) / np.maximum(hi - lo, 1e-6) - 1, selected)
            padded = np.zeros((8, 8), np.float32)
            padded[:, :7] = normalized
            mask = np.zeros_like(padded)
            mask[:, :7] = (frame + np.arange(8) < len(actions))[:, None]
            valid = np.asarray([frame + offset < len(actions) for offset in [2, 4, 6, 8]], dtype=bool)
            assert np.isfinite(padded).all() and not padded[:, 7].any() and not mask[:, 7].any()
            if key in old_windows:
                w = old_windows[key]
                assert w['RGB_converted_frame_indices'] == future_indices.tolist()
                assert np.array_equal(previous[key]['actions'], padded)
                assert np.array_equal(previous[key]['action_mask'], mask)
                assert np.array_equal(previous[key]['future_valid'], valid)
                overlap_checks += 1
            windows.append(dict(key=key, validation_index=len(windows), episode_index=index,
                frame=frame, task_index=episode['task_index'], raw_task_id=r['task_id'],
                instruction=episode['instruction'], split='validation', episode_length=episode['length'],
                RGB_converted_frame_indices=future_indices.tolist(),
                raw_RGB_state_indices=mapping[future_indices].tolist(),
                action_converted_frame_indices=action_indices.tolist(),
                raw_action_indices=mapping[action_indices].tolist(),
                action_valid=(frame + np.arange(8) < len(actions)).tolist(), future_valid=valid.tolist(),
                raw_arrays_path=r['arrays_path'], raw_arrays_sha256=r['arrays_sha256'],
                raw_XML_path=r['XML_path'], raw_XML_sha256=r['XML_sha256'],
                texture_seed=int(hashlib.sha256(('v14_train_texture:' + key).encode()).hexdigest()[:8], 16),
                existing_native_window=key in old_windows))
            labels.append(padded); masks.append(mask); future_masks.append(valid)
        for p in [Path(r['arrays_path']), Path(r['XML_path']), table_path]:
            sources[str(p)] = sha(p)
    assert len(windows) == 142 and len({w['key'] for w in windows}) == 142
    assert overlap_checks == 20 and len(missing_episodes) == 61
    assert all(w['episode_index'] not in train for w in windows)
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    storage = read(storage_path)
    destination = Path(storage['assets_root']) / 'data_provenance/v20_validation71_cpu_labels_attempt0'
    destination.mkdir(parents=True, exist_ok=False)
    arrays_path = destination / 'window_labels.npz'
    np.savez_compressed(arrays_path, keys=np.asarray([w['key'] for w in windows]),
                        actions=np.stack(labels), action_mask=np.stack(masks), future_valid=np.stack(future_masks))
    window_plan = dict(status='qualified142_validation_labels_native_RGB_not_complete',
        selection='ALL71 original held-out episodes; original deterministic quarter/three-quarter windows, no outcome selection',
        windows=windows, training_episode_overlap=False, original_split=[308, 71],
        old20_windows_and_labels_exact=True, native_missing_episodes=missing_episodes,
        new_model_or_rollout_results_used=False, sources=sources)
    with (HERE / 'windows.json').open('x') as stream:
        stream.write(json.dumps(window_plan, indent=2) + '\n')
    result = dict(status='completed_CPU_validation71_input_and_label_qualification',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), heldout_episodes=71,
        windows=142, per_dataset_task_episodes=dict(collections.Counter(e['task_index'] for e in episodes)),
        training_episode_overlap=False, old_native_episodes_reused=10, old20_labels_exact=True,
        missing_native_episodes=61, missing_native_windows=122, all_raw_states_XML_actions_available_and_hash_verified=True,
        old_LeRobot_RGB_used_as_native=False, new_proprio='unavailable until native rendering; never substitute old LeRobot proprio',
        normalized_action_shape=list(np.stack(labels).shape), arrays_path=str(arrays_path), arrays_sha256=sha(arrays_path),
        window_plan=str(HERE / 'windows.json'), window_plan_sha256=sha(HERE / 'windows.json'),
        renderer_imported=False, model_imported=False, new_GPU_jobs=0, new_training_updates=0, new_rollouts=0,
        expanded_native_validation='not_run; missing122 native RGB/current proprio records must be generated and admitted first',
        current_training_and40case_protocol='unchanged; current full6911229 continues',
        final_and_reserved='not_run', goal_achieved=False,
        limits='CPU data qualification is not new policy validation or evidence of OOD benefit. '
               'Task indices here are the original data split indices, not benchmark policy IDs.')
    with (HERE / 'qualification.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
