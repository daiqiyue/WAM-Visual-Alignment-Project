"""Verify closed-loop artifacts independently and compare like-for-like cases."""
from argparse import ArgumentParser
from collections import Counter
import csv
import os
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import ah, check_trial, paired
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v110_key_selected_evaluation import common as reference
from v110_key_selected_evaluation.audit import check_trial as check_reference
from v110_key_selected_evaluation.inference import pinned_model as reference_model
from v110_key_selected_evaluation.timing import checked_seconds

from .closed_loop import ARM, EVAL, FAMILY, MANIFEST, OUTPUT, build_manifest, cases_for_shard, checked_evaluation, pinned_model
from .production import checked_plan, read


def audit_case(dest, case, model, manifest):
    row = check_trial(dest, case, model, manifest['protocol_sha256'], require_v94_observer=False)
    m, trial = (read(dest / name) for name in ('metadata.json', 'trial_contract.json'))
    assert m['family'] == trial['family'] == FAMILY
    assert m['job_id'] == trial['started_job_id']
    assert m['manifest_sha256'] == trial['manifest_sha256'] == manifest['identity_sha256']
    assert m['checkpoint_step'] == trial['checkpoint_step'] == model['step']
    observed = read(dest / 'first_current_before_guard.json')
    assert observed['original_guard_unchanged'] and all(observed['field_exact'].values())
    sim = np.load(dest / 'initial_sim_state.npy', allow_pickle=False)
    with np.load(dest / 'first_current_before_guard.npz', allow_pickle=False) as first:
        hashes = dict(image_sha256=ah(first['image']), wrist_sha256=ah(first['wrist_image']),
                      proprio_sha256=ah(first['proprio']), instruction=str(first['instruction'].item()),
                      post_warmup_simulator_state_sha256=ah(sim))
    assert hashes == observed['actual'] == observed['expected'] == read(case['canonical_start_reference'])
    timing = checked_seconds(dict(available=True, **read(dest / 'policy_timing.json')), row['action_chunks'])
    row.update(source=FAMILY, actual_GPU_job=m['job_id'], checkpoint_step=model['step'],
               mean_policy_chunk_seconds=float(np.mean(timing)))
    return row


def categories(rows):
    yield 'Clean', [r for r in rows if r['suite'] == 'clean']
    labels = sorted({r['category'] for r in rows if r['suite'] == 'plus'})
    for label in labels:
        yield label, [r for r in rows if r['category'] == label]
    if labels:
        yield 'OOD', [r for r in rows if r['suite'] == 'plus']


def rates(rows):
    results = []
    for label, scope in categories(rows):
        for arm in sorted({r['arm'] for r in scope}):
            group = [r for r in scope if r['arm'] == arm]
            results.append(dict(category=label, arm=arm, successes=sum(r['success'] for r in group), trials=len(group)))
    return results


def audit(scope):
    manifest, protocol = checked_evaluation()
    model = pinned_model(checked_plan())
    shards = range(1) if scope == 'clean' else range(7)
    rows, sources = [], []
    for shard in shards:
        path = EVAL / 'evaluation' / ARM / f'shard{shard}/status.json'
        s = read(path)
        assert s['manifest_sha256'] == manifest['identity_sha256'] and s['status'] == 'completed'
        c = s['inference_contract']
        assert c == read(path.parent / 'inference_contract.json') and c['checkpoint_sha256'] == model['sha256']
        assert c['family'] == FAMILY and c['checkpoint_step'] == model['step']
        assert c['actual_reader_indices'] == list(range(8))*4 and c['strict_FP32_trainable_tensors'] == 336
        assert c['current_RGB_only'] and c['future_noise_latent_slots_present'] and c['original_native784_retained']
        assert not c['online_teacher'] and c['pre_freeze_and_frozen_physical_actions_exact']
        assert s['renderer_probe']['all_four_exact'] and s['renderer_probe']['policy_actions'] == 0
        assert s['IPC']['bitwise_equal_physical_actions']
        cases = cases_for_shard(manifest, protocol, shard)
        assert [r['case_id'] for r in s['results']] == [v['case_id'] for v in cases]
        for case, reported in zip(cases, s['results']):
            row = audit_case(OUTPUT / 'rollouts' / ARM / case['suite'] / case['case_id'], case, model, manifest)
            assert row['success'] == int(reported['success']) and row['steps'] == reported['steps']
            rows.append(row)
        sources.append(dict(path=str(path), sha256=sha(path), GPU_job=s['GPU_job'],
                            peak_torch_allocated_bytes=s['peak_torch_allocated_bytes']))
    assert len(rows) == len({r['case_id'] for r in rows}) == 20*len(shards)
    ledger = read(EVAL / 'budget.json')
    assert not ledger['active'] and {row['key'] for row in ledger['history']} == {ARM + '_' + r['case_id'] for r in rows}
    out = EVAL / (scope + '_results')
    out.mkdir(exist_ok=False)
    with (out / 'rollouts.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / 'summary.json', dict(status=f'verified_{scope}_spatial_development', utc=now(), valid_trials=len(rows),
          CPU_job=os.environ['SLURM_JOB_ID'], manifest_sha256=manifest['identity_sha256'],
          checkpoint_sha256=model['sha256'], checkpoint_step=model['step'], rates=rates(rows), shards=sources,
          rollouts_sha256=sha(out / 'rollouts.csv'), scope=manifest['scope']))


def compare():
    manifest, protocol = checked_evaluation()
    out = EVAL / 'full_results'
    summary = read(out / 'summary.json')
    assert summary['status'] == 'verified_full_spatial_development' and summary['valid_trials'] == 140
    assert summary['manifest_sha256'] == manifest['identity_sha256']
    assert sha(out / 'rollouts.csv') == summary['rollouts_sha256']
    _, baseline = reference_model('none')
    assert baseline['step'] == manifest['matched_reference_training_steps']
    locked_baseline = read(checked_plan()['baseline_result'])['selected_checkpoint']['receipt']
    assert baseline['receipt'] == locked_baseline
    old_complete = read(reference.BASE / 'full_completed.json')
    assert sha(old_complete['summary']) == old_complete['sha256']
    assert read(old_complete['summary'])['valid_rollouts'] == 420
    with (out / 'rollouts.csv').open(newline='') as stream:
        index = {r['case_id']: r for r in csv.DictReader(stream)}
    rows = []
    for case in protocol['cases']:
        r = index[case['case_id']]
        assert sha(r['metadata']) == r['metadata_sha256']
        r.update(success=int(r['success']), task_index=int(r['task_index']))
        old = check_reference(reference.ASSETS / 'rollouts/none' / case['suite'] / case['case_id'],
                              case, baseline, protocol['identity_sha256'])
        rows.extend([r, old])
    contrasts = []
    for label, group in categories(rows):
        contrast = paired(group, 'none', ARM)
        contrast.update(category=label, task_bootstrap_descriptive95_pp=cluster_interval(group, 'none', ARM))
        contrasts.append(contrast)
    write(out / 'matched_comparison.json', dict(status='verified_native_vs_spatial_same_cases', utc=now(),
          reference_sha256=baseline['sha256'], spatial_sha256=summary['checkpoint_sha256'],
          rates=rates(rows), contrasts=contrasts, scope=manifest['scope']))


def lock_protocol():
    from .closed_loop_gpu import run_cases

    assert callable(run_cases)
    assert not MANIFEST.exists()
    prepared = build_manifest()
    protocol = read(checked_plan()['evaluation_protocol'])
    assert Counter(c['category'] for c in protocol['cases']) == {
        'Clean': 20, 'Light Conditions': 40, 'Background Textures': 40, 'Sensor Noise': 40,
    }
    assert len({case['task_index'] for case in protocol['cases']}) == 10
    for shard in range(7):
        cases_for_shard(prepared, protocol, shard)
    write(MANIFEST, prepared)
    checked_evaluation()


if __name__ == '__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    parser = ArgumentParser()
    parser.add_argument('operation', choices=('lock', 'admit', 'clean', 'full', 'compare'))
    operation = parser.parse_args().operation
    if operation == 'lock':
        lock_protocol()
    elif operation == 'admit':
        from .closed_loop import admit

        admit()
    elif operation == 'compare':
        compare()
    else:
        audit(operation)
