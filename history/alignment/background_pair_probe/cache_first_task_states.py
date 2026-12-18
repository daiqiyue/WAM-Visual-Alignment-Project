"""Cache mapped raw trajectories without assuming a LeRobot RGB/state join.

Only the already action-identified first task is in scope.  Training and held-out
episodes retain their original split.  No image arrays, simulator or Torch are
used, and previously cached demo_1 states/actions are reused.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PLAN = BASE / 'evidence/state_cache_plan.json'
RESULT = BASE / 'evidence/state_cache_result.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def prepare():
    assert not PLAN.exists() and not RESULT.exists(), 'Preserve existing plans/results'
    mapping_path = BASE / 'evidence/first_task_action_identity_mapping.json'
    mapping = json.loads(mapping_path.read_text())
    prior_path = ROOT / 'alignment/counterfactual_data_audit/candidate_arrays_result.json'
    prior = json.loads(prior_path.read_text())
    tree_path = ROOT / 'alignment/v10/data_audit/assets/official_libero10_tree.json'
    tree = json.loads(tree_path.read_text())
    raw_path = json.loads((ROOT / 'alignment/counterfactual_data_audit/transform_join_result.json').read_text())['raw_path']
    selected = next(row for row in tree['files'] if row['path'] == raw_path)
    storage_path = ROOT / 'alignment/v6/storage.json'
    storage = json.loads(storage_path.read_text())
    candidates = []
    for row in mapping['rows']:
        assert row['unique_match'] and len(row['candidates']) == 1
        match = row['candidates'][0]
        split = row['original_split']
        assert match['raw_demo'] in mapping['eligible_raw_training_demos' if split == 'train' else 'eligible_raw_validation_demos']
        candidates.append(dict(episode_index=row['episode_index'], split=split, raw_demo=match['raw_demo'],
                               converted_frames=row['frames'], raw_action_indices=match['raw_action_indices']))
    assert len({row['raw_demo'] for row in candidates}) == len(candidates) == 41
    old = Path(prior['asset_dir'])
    sources = [Path(__file__), BASE / 'cache_states.sbatch', mapping_path, prior_path, tree_path,
               storage_path, ROOT / 'alignment/v10/data_audit/raw_schema.py',
               old / 'candidate_arrays.npz', old / 'raw_model.xml', old.parent / 'attempt1/raw_actions_all50_demos.npz']
    plan = dict(status='planned_CPU_state_qualification_only', created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                task_instruction=mapping['task_instruction'], raw_path=raw_path, revision=tree['revision'],
                remote_file_bytes=selected['size'], remote_transfer_cap_bytes=64 * 1024 ** 2,
                asset_dir=str(Path(storage['assets_root']) / 'data_provenance/background_paired_states_20261108/task00_attempt0'),
                existing_demo1_asset_dir=str(old), cached_actions=str(old.parent / 'attempt1/raw_actions_all50_demos.npz'),
                rows=sorted(candidates, key=lambda r: (r['split'], r['episode_index'])),
                train_episodes=33, validation_episodes=8, GPU_requested=False, policy_training_authorized=False,
                selection='All 41 unique first-task action-identity matches; no model outcomes used. Unknown raw demos excluded.',
                fixed_timing_test='raw obs joint_states[t] must equal world states[t+1,1:8]; record lags -1/0/+1 without fitting an offset',
                original_LeRobot_RGB_or_proprio_join_claimed=False,
                sources={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha(p) for p in sources})
    plan['identity_sha256'] = identity(plan)
    PLAN.write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps({k: plan[k] for k in ['status','identity_sha256','train_episodes','validation_episodes','remote_transfer_cap_bytes']}))


def run():
    assert os.environ.get('SLURM_JOB_ID'), 'Run data extraction on a CPU allocation'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 'torch' not in sys.modules
    assert not RESULT.exists(), 'Never overwrite an extraction result'
    plan = json.loads(PLAN.read_text())
    assert identity({k:v for k,v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    import numpy as np
    import h5py
    from v10.data_audit import raw_schema
    raw_schema.LIMIT = plan['remote_transfer_cap_bytes']
    output = Path(plan['asset_dir'])
    output.mkdir(parents=True, exist_ok=False)
    with np.load(plan['cached_actions']) as values:
        cached_actions = {name:values[name].copy() for name in values.files}
    with np.load(Path(plan['existing_demo1_asset_dir']) / 'candidate_arrays.npz') as values:
        existing = {name:values[name].copy() for name in values.files}
    result = dict(status='running', job_id=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
                  started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  asset_dir=str(output), rows=[], new_training_updates=0, new_rollouts=0, GPU_seconds=0,
                  original_LeRobot_RGB_or_proprio_join_verified=False, admitted_to_training=False,
                  raw_actions_redownloaded=False, raw_images_downloaded=False)
    remote = raw_schema.Ranges(f'https://huggingface.co/datasets/{raw_schema.REPO}/resolve/{plan["revision"]}/{plan["raw_path"]}', plan['remote_file_bytes'])
    failed = False
    try:
        with h5py.File(remote, 'r') as file:
            for row in plan['rows']:
                name = row['raw_demo']
                arrays = {'raw_original_actions': cached_actions[name]}
                if name == 'demo_1':
                    arrays.update(raw_simulator_states=existing['raw_simulator_states'], raw_joint_states=existing['raw_joint_states'])
                    xml = (Path(plan['existing_demo1_asset_dir']) / 'raw_model.xml').read_text()
                    provenance = 'reused_previous_demo1_state_cache'
                else:
                    demo = file['data'][name]
                    arrays.update(raw_simulator_states=demo['states'][:], raw_joint_states=demo['obs/joint_states'][:])
                    xml = demo.attrs['model_file']
                    xml = xml.decode() if isinstance(xml, bytes) else xml
                    provenance = 'pinned_public_raw_HTTP_ranges_states_joints_XML_only'
                states = arrays['raw_simulator_states']; joints = arrays['raw_joint_states']; actions = arrays['raw_original_actions']
                assert len(actions) == len(states) == len(joints) and states.shape[1] == 47 and joints.shape[1] == 7
                assert all(np.isfinite(a).all() for a in arrays.values())
                indices = np.asarray(row['raw_action_indices'], dtype=np.int64)
                assert len(indices) == row['converted_frames'] and np.all(np.diff(indices) > 0) and indices[-1] < len(actions)
                arrays['converted_to_raw_action_indices'] = indices
                timing = []
                for lag in [-1, 0, 1]:
                    t = np.arange(len(joints)); t = t[(t + lag >= 0) & (t + lag < len(states))]
                    delta = states[t + lag, 1:8] - joints[t]
                    timing.append(dict(raw_state_offset_from_raw_obs=lag, compared_frames=len(t),
                                       RMS=float(np.sqrt(np.mean(delta ** 2))), max_abs_error=float(np.abs(delta).max())))
                fixed_pass = timing[2]['max_abs_error'] <= 1e-10
                directory = output / row['split'] / f'episode_{row["episode_index"]:06d}_{name}'
                directory.mkdir(parents=True, exist_ok=False)
                array_path = directory / 'arrays.npz'; xml_path = directory / 'model.xml'
                np.savez_compressed(array_path, **arrays); xml_path.write_text(xml)
                item = dict(episode_index=row['episode_index'], split=row['split'], raw_demo=name,
                            converted_frames=row['converted_frames'], raw_frames=len(states),
                            timing=timing, fixed_pre_action_timing_pass=fixed_pass, provenance=provenance,
                            arrays_path=str(array_path), arrays_sha256=sha(array_path),
                            XML_path=str(xml_path), XML_sha256=sha(xml_path))
                result['rows'].append(item)
                (output / 'progress.json').write_text(json.dumps(result, indent=2) + '\n')
                print(json.dumps({k:item[k] for k in ['episode_index','split','raw_demo','fixed_pre_action_timing_pass']}), flush=True)
        result.update(status='completed_first_task_state_cache', train_episodes=sum(r['split']=='train' for r in result['rows']),
                      validation_episodes=sum(r['split']=='validation' for r in result['rows']),
                      all_fixed_timing_pass=all(r['fixed_pre_action_timing_pass'] for r in result['rows']),
                      cached_state_frames=sum(r['raw_frames'] for r in result['rows']),
                      all_action_identity_matches_inherited=True, split_overlap=False)
    except Exception as error:
        failed = True
        # Do not log redirected/signed URLs, response headers, or an exception repr.
        result.update(status='failed_first_task_state_cache', error_type=type(error).__name__,
                      HTTP_status=error.code if isinstance(error, urllib.error.HTTPError) else None)
    finally:
        result.update(finished_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      raw_bytes_transferred=remote.transferred, HTTP_range_requests=remote.requests,
                      torch_imported='torch' in sys.modules, simulator_initialized=False,
                      scope='First task only. Raw action identity preserves original split. New native rerenders are a new data domain, not paired LeRobot RGB.')
        RESULT.write_text(json.dumps(result, indent=2) + '\n')
        (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k:v for k,v in result.items() if k!='rows'}), flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    prepare() if args.prepare else run()
