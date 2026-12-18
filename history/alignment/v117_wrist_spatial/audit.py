"""Read exact rollout artifacts and pair same-case controls after completion."""
from argparse import ArgumentParser
import csv
import os

import numpy as np

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import ah, check_trial, paired
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v110_key_selected_evaluation.timing import checked_seconds
from v114_dino_spatial_relation.closed_loop_audit import categories, rates

from .closed_loop import ARM, EVAL, FAMILY, OUTPUT, admit, cases_for_shard, checked_evaluation, model
from .production import read


def verify_case(path, case, selected, m, job):
    row = check_trial(path, case, selected, m['protocol_sha256'], require_v94_observer=False)
    meta, trial, guard = [read(path / f) for f in ('metadata.json', 'trial_contract.json', 'first_current_before_guard.json')]
    assert meta['GPU_job'] == trial['started_job_id'] == job
    assert meta['family'] == trial['family'] == FAMILY
    assert meta['manifest_sha256'] == trial['manifest_sha256'] == m['identity_sha256']
    assert meta['checkpoint_step'] == trial['checkpoint_step'] == selected['step'] and not meta['online_teacher']
    assert guard['original_guard_unchanged'] and all(guard['field_exact'].values())
    sim = np.load(path / 'initial_sim_state.npy', allow_pickle=False)
    with np.load(path / 'first_current_before_guard.npz', allow_pickle=False) as item:
        actual = dict(image_sha256=ah(item['image']), wrist_sha256=ah(item['wrist_image']),
                      proprio_sha256=ah(item['proprio']), instruction=str(item['instruction'].item()),
                      post_warmup_simulator_state_sha256=ah(sim))
    assert actual == guard['actual'] == guard['expected'] == read(case['canonical_start_reference'])
    seconds = checked_seconds(dict(available=True, **read(path / 'policy_timing.json')), row['action_chunks'])
    return dict(row, source=FAMILY, GPU_job=job, checkpoint_step=selected['step'], mean_policy_chunk_seconds=float(np.mean(seconds)))


def audit(scope):
    m, protocol, p, _ = checked_evaluation()
    selected = model(p)
    assert selected['sha256'] == m['checkpoint_sha256']
    rows, sources = [], {}
    for shard in range(1 if scope == 'clean' else 7):
        path = EVAL / 'evaluation' / ARM / f'shard{shard}/status.json'
        s = read(path)
        assert s['status'] == 'completed' and s['manifest_sha256'] == m['identity_sha256']
        assert s['renderer_preflight']['all_four_exact'] and s['renderer_preflight']['policy_actions'] == 0
        assert s['IPC']['bitwise_equal_physical_actions']
        c = s['inference_contract']
        assert c == read(path.parent / 'inference_contract.json')
        assert c['checkpoint_sha256'] == selected['sha256'] and c['strict_tensors'] == 336
        assert c['actual_reader_indices'] == list(range(8))*4 and c['actual_memory_shape'] == [784, 2048]
        assert c['cameras'] == ['external', 'wrist'] and c['teacher_absent'] and not c['true_future_input']
        assert c['frozen_actions_exact'] and all(indices == list(range(8)) for indices in c['actual_action_positions'])
        cases = cases_for_shard(m, protocol, shard)
        assert [r['case_id'] for r in s['results']] == [case['case_id'] for case in cases]
        for case, reported in zip(cases, s['results']):
            r = verify_case(OUTPUT / 'rollouts' / case['suite'] / case['case_id'], case, selected, m, s['GPU_job'])
            assert r['success'] == int(reported['success']) and r['steps'] == reported['steps']
            rows.append(r)
        sources[str(path)] = sha(path)
    assert len(rows) == len({r['case_id'] for r in rows}) == (20 if scope == 'clean' else 140)
    ledger = read(EVAL / 'budget.json')
    assert not ledger['active'] and {r['key'] for r in ledger['history']} == {ARM+'_'+r['case_id'] for r in rows}
    out = EVAL / f'{scope}_results'
    out.mkdir(exist_ok=False)
    path = out / 'rollouts.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / 'summary.json', dict(utc=now(), status=f'verified_wrist_{scope}_development', CPU_job=os.environ['SLURM_JOB_ID'],
          valid_trials=len(rows), manifest_sha256=m['identity_sha256'], protocol_sha256=m['protocol_sha256'],
          checkpoint_sha256=selected['sha256'], checkpoint_step=selected['step'], rates=rates(rows),
          source_status_hashes=sources, rollouts_sha256=sha(path), scope=m['scope']))


def compare():
    from v110_key_selected_evaluation.common import BASE as NATIVE
    from v114_dino_spatial_relation.closed_loop import EVAL as UNIFORM, checked_evaluation as checked_uniform

    m, protocol, p, _ = checked_evaluation()
    own = EVAL / 'full_results'
    checkpoint_hashes = {'wrist': m['checkpoint_sha256'],
                         'none': read(p['baseline_result'])['selected_checkpoint']['receipt']['sha256'],
                         'spatial': read(UNIFORM / 'full_results/summary.json')['checkpoint_sha256']}
    rows, provenance = [], {}
    for folder, arm, total in ((own, 'wrist', 140), (UNIFORM/'full_results', 'spatial', 140),
                                (NATIVE/'full_results', 'none', 420)):
        summary_path = folder / 'summary.json'
        proof = read(summary_path)
        assert proof.get('valid_trials', proof.get('valid_rollouts')) == total
        if arm == 'spatial':
            uniform, uniform_protocol = checked_uniform()
            assert proof['manifest_sha256'] == uniform['identity_sha256']
            assert uniform_protocol['identity_sha256'] == m['protocol_sha256']
        else:
            assert proof['protocol_sha256'] == m['protocol_sha256']
        path = folder / 'rollouts.csv'
        if arm != 'none':
            assert sha(path) == proof['rollouts_sha256']
        else:
            native_proof = read(NATIVE / 'full_completed.json')
            assert str(summary_path) == native_proof['summary'] and sha(summary_path) == native_proof['sha256']
        with path.open(newline='') as stream:
            subset = [r for r in csv.DictReader(stream) if r['arm'] == arm]
        assert {r['case_id'] for r in subset} == {x['case_id'] for x in protocol['cases']} and len(subset) == 140
        assert all(r['checkpoint_sha256'] == checkpoint_hashes[arm] and sha(r['metadata']) == r['metadata_sha256'] for r in subset)
        rows.extend(dict(r, success=int(r['success']), task_index=int(r['task_index'])) for r in subset)
        provenance[arm] = dict(summary_sha256=sha(summary_path), csv_sha256=sha(path))
    contrasts = []
    for label, group in categories(rows):
        for reference in ('none', 'spatial'):
            c = paired(group, reference, 'wrist')
            c.update(category=label, task_bootstrap_descriptive95_pp=cluster_interval(group, reference, 'wrist'))
            contrasts.append(c)
    write(own / 'matched_comparisons.json', dict(status='verified_wrist_vs_uniform_and_native', utc=now(),
          checkpoint_sha256=checkpoint_hashes, sources=provenance, rates=rates(rows), contrasts=contrasts, scope=m['scope']))


if __name__ == '__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    parser = ArgumentParser()
    parser.add_argument('operation', choices=('admit', 'clean', 'full', 'compare'))
    args = parser.parse_args()
    if args.operation == 'admit':
        admit()
    elif args.operation == 'compare':
        compare()
    else:
        audit(args.operation)
