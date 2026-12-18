"""Audit completed OOD rollouts and compare the identical native baseline cases."""
import csv
from pathlib import Path

from v33.common import now, sha, write
from v100_native_relation_evaluation import audit as baseline_audit
from v100_native_relation_evaluation.common import BASE as NATIVE, checked_plan as checked_native

from .audit import check_trial, read
from .common import BASE, checked_plan


def collect():
    execution, protocol = checked_plan()
    _, baseline_protocol = checked_native()
    assert protocol['cases'] == baseline_protocol['cases']
    clean = read(BASE / 'clean_results/summary.json')
    assert clean['status'] == 'completed_clean_fresh_head_development_CPU_verified'
    assert clean['execution_plan_sha256'] == execution['identity_sha256']
    assert clean['checkpoint_step'] == 20000
    model = dict(arm='fresh_head', step=20000, sha256=clean['checkpoint_sha256'])
    prior = read(NATIVE / 'full_completed.json')
    assert sha(prior['summary']) == prior['sha256']
    assert read(prior['summary'])['valid_rollouts'] == 420
    with (NATIVE / 'full_results/rollouts.csv').open(newline='') as stream:
        reference = {row['case_id']: row for row in csv.DictReader(stream) if row['arm']=='none'}
    assert len(reference) == 140
    rows = []
    completed_shards = []
    for shard in range(1, 7):
        path = BASE / 'evaluation/fresh_head' / f'shard{shard}' / 'status.json'
        if not path.exists():
            continue
        state = read(path)
        assert state['status'] in ('running', 'completed', 'infrastructure_error')
        assert state['execution_plan_sha256'] == execution['identity_sha256']
        assert state['protocol_sha256'] == protocol['identity_sha256']
        assert state['completed_trials'] == len(state['results'])
        if not state['results']:
            continue
        assert state['checkpoint_sha256'] == model['sha256']
        cases = {case['case_id']: case for case in protocol['cases'][20*shard:20*(shard+1)]}
        if state['status'] == 'completed':
            assert len(state['results']) == 20
            completed_shards.append(shard)
        for saved in state['results']:
            key = saved['case_id']
            case = cases[key]
            row = check_trial(Path(saved['metadata']).parent, case, model, protocol['identity_sha256'])
            assert row['steps'] == saved['steps'] and row['success'] == int(saved['success'])
            old = reference[key]
            assert old['protocol_sha256'] == baseline_protocol['identity_sha256']
            old_row = baseline_audit.check_trial(Path(old['metadata']).parent, case,
                dict(arm='none', sha256=old['checkpoint_sha256']), baseline_protocol['identity_sha256'])
            assert old_row['success'] == int(old['success']) and old_row['metadata_sha256'] == old['metadata_sha256']
            rows.append(dict(row, baseline_success=old_row['success'], baseline_steps=old_row['steps'],
                             baseline_video=old_row['video'], paired_delta=row['success']-old_row['success']))
    assert len(rows) == len({row['case_id'] for row in rows})
    counts = {}
    for category in ('Light Conditions', 'Background Textures', 'Sensor Noise'):
        part = [row for row in rows if row['category'] == category]
        counts[category] = dict(audited=len(part), planned=40,
            fresh_success=sum(row['success'] for row in part), baseline_success=sum(row['baseline_success'] for row in part),
            gains=[row['case_id'] for row in part if row['paired_delta'] == 1],
            losses=[row['case_id'] for row in part if row['paired_delta'] == -1])
    return dict(utc=now(), audited_OOD=len(rows), planned_OOD=120, GPU_completed_shards=completed_shards,
                counts=counts, rows=rows, scope='Same-case progress readback. The full result requires independent CPU summary. Different models, no single-factor attribution.')


if __name__ == '__main__':
    result = collect()
    write(BASE / 'matched_progress_latest.json', result)
    print({key: result[key] for key in ('audited_OOD', 'planned_OOD', 'GPU_completed_shards', 'counts')})
