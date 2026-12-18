"""Admit and audit a clean-selected interpolation on fixed direct rollouts."""

import csv
import fcntl
import json
import os
from pathlib import Path
import time

from v33.common import SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired, read
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v100_native_relation_evaluation.common import BASE as PRIOR
from v110_key_selected_evaluation.common import checked_plan as native_protocol
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v119_wrist_change.paired_evaluation import (
    ARMS, STEPS, ARM_LIMIT, CASE_LIMIT, CAP, asset_arm, cases_for_shard,
)
from v119_wrist_change.production import checked_plan as weighted_plan, reserve


BASE = Path(__file__).resolve().parent
EVAL = BASE / 'evaluation'
OUTPUT = SHARED / 'assets/cosmos_visual_alignment/v121_adapter_interpolation'
FAMILY = 'v121_clean_selected_adapter_interpolation'
ARM = 'interpolated'
MANIFEST = EVAL / 'manifest.json'
FIXTURES = ('clean_t00_i07', 'clean_t05_i07', 'plus_t00_c1_v0_i07', 'plus_t00_c2_v0_i07')
NODES = ('compute-node', 'compute-node')
LIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'RESIZING', 'not_yet_visible'}


def historical_rows(proof):
    source = PRIOR / 'full_results/rollouts.csv'
    assert sha(source) == proof['old_csv_sha256']
    with source.open(newline='') as stream:
        rows = {r['case_id']: r for r in csv.DictReader(stream) if r['arm'] == 'none'}
    assert len(rows) == 140
    assert all(r['checkpoint_sha256'] == proof['old_5k'] and r['protocol_sha256'] == proof['old_protocol_sha256']
               for r in rows.values())
    return rows


def capacity():
    with storage_snapshot_lock():
        base = reserve(weighted_plan())
        other = sum(max(0, ARM_LIMIT-used_bytes(asset_arm(step, arm))) for step in STEPS for arm in ARMS)
        remaining = max(0, ARM_LIMIT-used_bytes(OUTPUT))
        total = base['used_bytes'] + base['anticipated_bytes'] + other + remaining
        record = dict(utc=now(), existing=base, v119_remaining_eval_bytes=other,
                      v121_remaining_eval_bytes=remaining, projected_bytes=total,
                      cap_bytes=CAP, passed=total <= CAP)
        write(EVAL / 'capacity.json', record)
    return record


def screen_selection():
    submit_record = read(BASE / 'submission.json')
    job = submit_record['GPU_job']
    state, code = observe(job)
    if state in LIVE:
        return state, None, None
    if (state, code) != ('COMPLETED', '0:0'):
        return 'terminal_screen_requires_review', None, None
    path = BASE / f'GPU_{job}' / 'completed.json'
    result = read(path)
    plan = read(BASE / 'plan.json')
    assert result['GPU_job'] == job and result['plan_sha256'] == plan['identity_sha256']
    assert result['status'] == 'completed_clean_only_adapter_interpolation'
    assert result['new_optimizer_updates'] == result['new_scored_rollouts'] == 0
    assert [p['alpha'] for p in result['points']] == plan['alphas']
    assert all(len(p['rows']) == len(plan['indices']) for p in result['points'])
    if not result['endpoints_reproduced']:
        return 'endpoint_replay_failed', path, None
    ceiling = result['points'][0]['mean_action_FM'] * plan['max_relative_clean_FM']
    alpha = max(p['alpha'] for p in result['points'] if p['mean_action_FM'] <= ceiling)
    assert alpha == result['selected_alpha']
    return ('selected_new_candidate' if 0 < alpha < 1 else 'selected_existing_endpoint'), path, alpha


def admit(screen, alpha):
    assert not MANIFEST.exists() and 0 < alpha < 1
    _, protocol = native_protocol()
    proof_path = BASE / 'native_reference_equivalence.json'
    proof = read(proof_path)
    plan = read(BASE / 'plan.json')
    assert proof['plan_sha256'] == sha(BASE / 'plan.json') and proof['exact_case_list']
    assert proof['tensor_count'] == proof['tensors_exact'] == 336 and not proof['non_exact_tensors']
    assert proof['native_endpoint'] == plan['endpoints']['native']['checkpoint']['sha256']
    historical = historical_rows(proof)
    assert set(historical) == {case['case_id'] for case in protocol['cases']}
    fixture = {}
    model = dict(arm='none', step=5000, sha256=proof['old_5k'])
    for cid in FIXTURES:
        row = historical[cid]
        meta = Path(row['metadata'])
        case = next(c for c in protocol['cases'] if c['case_id'] == cid)
        checked = check_trial(meta.parent, case, model, proof['old_protocol_sha256'], require_v94_observer=False)
        assert checked['metadata_sha256'] == row['metadata_sha256']
        first = meta.parent / 'first_current_before_guard.npz'
        assert read(meta.parent / 'first_current_before_guard.json')['actual'] == read(case['canonical_start_reference'])
        trace = meta.parent / 'action_trace.jsonl'
        with trace.open() as source:
            initial = json.loads(source.readline())
        assert initial['video_seed'] == 7 and initial['action_seed'] == 8
        fixture[cid] = dict(path=str(first), sha256=sha(first), video_seed=7,
                            expected_action_sha256=initial['action_sha256'], canonical=case['canonical_start_reference'])
    room = capacity()
    if not room['passed']:
        return False
    sources = ('evaluation.py', 'evaluate_gpu.py', 'EVALUATE_GPU.sbatch')
    recipe = dict(alpha=alpha, screen_plan_sha256=proof['plan_sha256'],
                  source_checkpoints={k: row['checkpoint']['sha256'] for k,row in plan['endpoints'].items()},
                  trainable_parameter_operation='ordered FP32 torch.lerp of saved trainable tensors')
    manifest = dict(family=FAMILY, recipe=recipe, recipe_sha256=digest(recipe),
                    screen=str(screen), screen_sha256=sha(screen), ref_proof_sha256=sha(proof_path),
                    protocol_sha256=protocol['identity_sha256'], case_ids=[c['case_id'] for c in protocol['cases']],
                    historical_native_sha256=proof['old_5k'], historical_csv_sha256=proof['old_csv_sha256'],
                    fixtures=fixture, capacity=room,
                    sources={name:sha(BASE / name) for name in sources})
    manifest['identity_sha256'] = digest(manifest)
    write(MANIFEST, manifest)
    return True


def checked():
    m = read(MANIFEST)
    _, protocol = native_protocol()
    assert m['identity_sha256'] == digest({k: v for k,v in m.items() if k != 'identity_sha256'})
    assert m['recipe_sha256'] == digest(m['recipe']) and m['family'] == FAMILY
    assert m['case_ids'] == [c['case_id'] for c in protocol['cases']]
    assert m['protocol_sha256'] == protocol['identity_sha256'] and m['capacity']['passed']
    assert sha(m['screen']) == m['screen_sha256'] and sha(BASE / 'plan.json') == m['recipe']['screen_plan_sha256']
    assert all(sha(BASE / name) == value for name,value in m['sources'].items())
    return m, protocol


def proof_path(shard):
    return EVAL / f'verified_shard{shard}.json'


def audit(shard, job):
    m, protocol = checked()
    status_path = EVAL / f'shard{shard}/GPU_{job}/status.json'
    status = read(status_path)
    assert status['status'] == 'completed' and status['job'] == job
    assert status['manifest_sha256'] == m['identity_sha256'] and status['recipe_sha256'] == m['recipe_sha256']
    assert status['renderer_probe']['all_four_exact'] and status['renderer_probe']['policy_actions'] == 0
    assert status['IPC']['bitwise_equal_physical_actions']
    assert status['inference']['teacher_absent'] and status['inference']['actual_native_reader_count'] == 32
    assert tuple(status['inference']['reference_action_parity']) == FIXTURES
    assert all(status['inference']['reference_action_parity'].values())
    parameter_sha = status['inference']['interpolated_parameter_sha256']
    if shard:
        assert parameter_sha == read(proof_path(0))['interpolated_parameter_sha256']
    candidates, references = [], []
    reference_proof = BASE / 'native_reference_equivalence.json'
    assert sha(reference_proof) == m['ref_proof_sha256']
    proof = read(reference_proof)
    historical = historical_rows(proof)
    candidate_model = dict(arm=ARM, step=5000, sha256=m['recipe_sha256'])
    old_model = dict(arm='none', step=5000, sha256=m['historical_native_sha256'])
    cases = cases_for_shard(protocol, shard)
    assert [r['case_id'] for r in status['results']] == [c['case_id'] for c in cases]
    for case, reported in zip(cases, status['results'], strict=True):
        cid = case['case_id']
        dst = OUTPUT / 'rollouts' / case['suite'] / cid
        row = check_trial(dst, case, candidate_model, protocol['identity_sha256'], require_v94_observer=False)
        meta = read(dst / 'metadata.json')
        assert meta['manifest_sha256'] == m['identity_sha256'] and meta['GPU_job'] == job
        assert meta['interpolated_parameter_sha256'] == parameter_sha
        assert row['success'] == reported['success'] and row['steps'] == reported['steps']
        old = historical[cid]
        prior = check_trial(Path(old['metadata']).parent, case, old_model, proof['old_protocol_sha256'],
                            require_v94_observer=False)
        assert all(str(prior[k]) == old[k] for k in ('success','steps','metadata_sha256','executed_action_array_sha256'))
        candidates.append(dict(row, source=FAMILY))
        references.append(dict(prior, source='reused_exact_native5k_reference'))
    assert not proof_path(shard).exists()
    write(proof_path(shard), dict(utc=now(), status='verified', job=job, manifest_sha256=m['identity_sha256'],
          interpolated_parameter_sha256=parameter_sha, verified_source_sha256=sha(status_path),
          rows=candidates+references))


def summarize():
    m, _ = checked()
    evidence = [read(proof_path(i)) for i in range(7)]
    assert all(r['manifest_sha256'] == m['identity_sha256'] for r in evidence)
    rows = [row for shard in evidence for row in shard['rows']]
    assert len(rows) == len({(r['arm'],r['case_id']) for r in rows}) == 280
    categories = {}
    for category in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        group = [r for r in rows if r['category'] == category or (category == 'OOD' and r['suite'] == 'plus')]
        categories[category] = dict(**paired(group,'none',ARM),
            native_successes=sum(r['success'] for r in group if r['arm']=='none'),
            interpolated_successes=sum(r['success'] for r in group if r['arm']==ARM),
            task_cluster_95pp=cluster_interval(group,'none',ARM))
    write(EVAL / 'summary.json', dict(utc=now(), status='verified_full_exposed_development',
          manifest_sha256=m['identity_sha256'], alpha=m['recipe']['alpha'], new_rollouts=140,
          reused_rollouts=140, categories=categories, rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    EVAL.mkdir(exist_ok=True)
    path = EVAL / 'dispatch.json'
    with (EVAL / 'dispatch.lock').open('a') as slot:
        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = read(path) if path.is_file() else dict(records=[])

        def save(state):
            report.update(utc=now(), state=state, CPU_job=os.environ['SLURM_JOB_ID'],
                          CPU_step=os.environ.get('SLURM_STEP_ID'))
            write(path, report)

        end = time.monotonic()+51_000
        while time.monotonic() < end:
            if not MANIFEST.is_file():
                state, screen, alpha = screen_selection()
                save(state)
                if state in LIVE:
                    time.sleep(25)
                    continue
                if state != 'selected_new_candidate':
                    return
                if not admit(screen,alpha):
                    save('shared_capacity_insufficient')
                    return
            missing = [i for i in range(7) if not proof_path(i).is_file()]
            if not missing:
                if not (EVAL / 'summary.json').is_file():
                    summarize()
                save('all_140_new_rollouts_verified')
                return
            shard = missing[0]
            last = next((r for r in report['records'] if r['shard']==shard), None)
            if last:
                state, code = observe(last['job'])
                last.update(slurm_state=state, exit_code=code)
                if (state,code) == ('COMPLETED','0:0'):
                    audit(shard,last['job'])
                    save('shard_independently_verified')
                    continue
                if state not in LIVE:
                    save('terminal_shard_preserved_for_inspection')
                    return
            else:
                job = submit([f'--nodelist={NODES[shard % len(NODES)]}', str(BASE / 'EVALUATE_GPU.sbatch'), str(shard)])
                if job:
                    report['records'].append(dict(shard=shard,job=job))
                    save('gpu_shard_submitted')
                else:
                    save('slurm_submit_slots_exhausted')
            time.sleep(25)
        save('allocation_ending_preserved_all_receipts')


if __name__ == '__main__':
    dispatch()
