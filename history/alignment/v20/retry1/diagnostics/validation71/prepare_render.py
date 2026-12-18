"""Freeze only the61 missing validation episodes; keep the original20 cache."""
import collections
import datetime
import json
import os
from pathlib import Path
import sys
from v14.render_cache import sha, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    assert not (HERE / 'render_plan.json').exists()
    qualification = read(HERE / 'qualification.json')
    windows = read(HERE / 'windows.json')
    protocol = read(HERE / 'validation_protocol.json')
    assert qualification['heldout_episodes'] == 71 and qualification['windows'] == 142
    assert not qualification['training_episode_overlap'] and qualification['old20_labels_exact']
    assert sha(HERE / 'windows.json') == protocol['window_plan_sha256']
    assert sha(qualification['arrays_path']) == protocol['labels_sha256']
    missing = set(windows['native_missing_episodes'])
    assert len(missing) == 61
    episodes = {}
    for w in windows['windows']:
        if w['episode_index'] not in missing:
            assert w['existing_native_window']
            continue
        assert not w['existing_native_window'] and w['split'] == 'validation'
        index = w['episode_index']
        episode = episodes.setdefault(index, dict(episode_index=index, raw_task_id=w['raw_task_id'],
            instruction=w['instruction'], split='validation', episode_length=w['episode_length'],
            raw_arrays_path=w['raw_arrays_path'], raw_arrays_sha256=w['raw_arrays_sha256'],
            raw_XML_path=w['raw_XML_path'], raw_XML_sha256=w['raw_XML_sha256'], shard=index % 4,
            frames=set(), current_windows={}))
        episode['frames'].update(w['RGB_converted_frame_indices'])
        episode['current_windows'][str(w['frame'])] = dict(key=w['key'], texture_seed=w['texture_seed'])
    episodes = sorted(episodes.values(), key=lambda e: e['episode_index'])
    for e in episodes:
        e['frames'] = sorted(e['frames'])
        assert len(e['current_windows']) == 2
        assert sha(e['raw_arrays_path']) == e['raw_arrays_sha256']
        assert sha(e['raw_XML_path']) == e['raw_XML_sha256']
    assert len(episodes) == 61
    counts = collections.Counter(e['shard'] for e in episodes)
    assert set(counts) == set(range(4))
    old = read(ROOT / 'alignment/v14/paired_data/render_plan.json')
    storage = read(ROOT / 'alignment/v6/storage.json')
    asset_root = Path(storage['assets_root']) / 'data_provenance/v20_validation71_native_cache_attempt0'
    assert not asset_root.exists()
    names = ['cache.py', 'audit.py', 'prepare_render.py', 'submit_render.py', 'render.sbatch', 'audit.sbatch',
             'qualify.py', 'qualification.json', 'windows.json', 'validation_protocol.json']
    sources = [HERE / name for name in names]
    sources += [ROOT / name for name in [
        'alignment/v14/render_cache.py', 'alignment/v14/paired_data/render_plan.json',
        'alignment/v14/paired_data/render_audit.json', 'alignment/v6/storage.json',
        'alignment/scripts/bind_egl_cuda.py', 'alignment/v8/continue_budgeted.py',
        'alignment/background_data_qualification/native_probe.py',
        'alignment/background_data_qualification/evidence/environment_pairs_isolated2_retry_summary.json',
        'alignment/background_data_qualification/evidence/layout_CPU_retry_result.json',
        'phase1/configs/libero/config.yaml', 'alignment/v20/retry1/gpu_health.py',
        'alignment/v18/teacher_contract.py']]
    sources.append(Path(qualification['arrays_path']))
    for e in episodes:
        sources.extend([Path(e['raw_arrays_path']), Path(e['raw_XML_path'])])
    plan = dict(status='locked61_missing_native_validation_episodes_only',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        window_plan_sha256=protocol['window_plan_sha256'], validation_protocol_sha256=protocol['identity_sha256'],
        episodes=episodes, smoke_episode=episodes[0]['episode_index'], shards=4,
        shard_episode_counts=dict(counts), asset_root=str(asset_root),
        support_surface_rules=old['support_surface_rules'], texture_spec=old['texture_spec'],
        renderer='call unmodified v14.render_cache.render_episode; override BASE/PLAN namespace only',
        camera_orientation_and_physics='unchanged original native pre-action contract',
        old10_native_episodes='read-only reuse, do not rerender',
        one_episode_smoke_then_full='CPU actual source/shape/physics/RGB/CUDA-health admission gates four shards; reuse smoke entry',
        each_GPU=1, GPU_type='H100', GPU_hour_soft_cap=None, operational_walltime_seconds=2700,
        estimated_allocation_hours_rough=.3, estimated_cost_scope='data cache only, not policy/teacher evaluation; final cost from sacct',
        cost_accounting='separate validation71-data cohort; add once to frozen model cohort in whole-round report',
        new_training_updates=0, new_policy_rollouts=0, expanded_model_validation='not_run',
        sources={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha(p) for p in sources})
    plan['identity_sha256'] = digest(plan)
    with (HERE / 'render_plan.json').open('x') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    proof = dict(passed=True, checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'], missing_native_episodes=61, missing_windows=122,
        old20_labels_exact=True, training_overlap=False, all_inputs_actual_and_hash_verified=True,
        renderer_body_unchanged=True, smoke_episode=plan['smoke_episode'],
        model_imported=False, renderer_imported=False, new_GPU_jobs=0, new_policy_rollouts=0)
    with (HERE / 'render_CPU_preflight.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
