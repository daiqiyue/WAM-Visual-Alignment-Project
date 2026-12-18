"""Verify each real simulator outcome, with exact-match reuse of the uniform arm."""
from collections import Counter
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import ah, check_trial, paired
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v117_wrist_spatial import closed_loop as original
from v117_wrist_spatial import production as uniform

from .paired_evaluation import ARMS, FAMILY, asset_arm, cases_for_shard, checked, endpoint


def receipt(step, arm, shard):
    return endpoint(step)/arm/f'verified_shard{shard}.json'


def record(m, step, arm, shard, source, rows, reused):
    assert len(rows)==len({r['case_id'] for r in rows})==20
    out = receipt(step, arm, shard)
    assert not out.exists()
    write(out,dict(utc=now(),status='verified_fixed_shard',step=step,arm=arm,shard=shard,
        manifest_sha256=m['identity_sha256'],checkpoint_sha256=m['models'][arm]['checkpoint']['sha256'],
        source=str(source),source_sha256=sha(source),reused_original_uniform=reused,rows=rows))


def audit_gpu(step, arm, shard, job):
    m, protocol = checked(step)
    status = endpoint(step)/arm/f'shard{shard}'/f'GPU_{job}'/'status.json'
    s = uniform.read(status)
    cp = m['models'][arm]['checkpoint']
    assert s['status']=='completed' and s['family']==FAMILY and s['GPU_job']==job
    assert s['manifest_sha256']==m['identity_sha256'] and s['checkpoint_sha256']==cp['sha256']
    assert s['renderer_probe']['all_four_exact'] and s['renderer_probe']['policy_actions']==0
    assert s['IPC']['bitwise_equal_physical_actions']
    model = dict(arm=arm,step=step,sha256=cp['sha256'])
    proof = s['inference_contract']
    assert proof==uniform.read(status.parent/'inference_contract.json') and proof['model']==model
    assert proof['teacher_absent'] and proof['future_target_absent'] and proof['frozen_actions_exact']
    assert proof['native_readers']==32
    assert proof['actual_action_positions'] and all(row==list(range(8)) for row in proof['actual_action_positions'])
    cases = cases_for_shard(protocol, shard)
    assert [r['case_id'] for r in s['results']]==[c['case_id'] for c in cases]
    rows = []
    for case, reported in zip(cases, s['results'], strict=True):
        folder = asset_arm(step,arm)/'rollouts'/case['suite']/case['case_id']
        row = check_trial(folder, case, model, protocol['identity_sha256'], require_v94_observer=False)
        meta, contract, guard = [uniform.read(folder/name) for name in (
            'metadata.json','trial_contract.json','first_current_before_guard.json')]
        assert meta['GPU_job']==contract['started_job_id']==job
        assert meta['family']==contract['family']==FAMILY
        assert meta['checkpoint_step']==contract['checkpoint_step']==step
        assert meta['manifest_sha256']==contract['manifest_sha256']==m['identity_sha256']
        assert row['steps']==reported['steps'] and row['success']==reported['success']
        assert guard['original_guard_unchanged'] and all(guard['field_exact'].values())
        with np.load(folder/'first_current_before_guard.npz',allow_pickle=False) as first:
            initial = {key+'_sha256':ah(first[key]) for key in ('image','proprio')}
            initial['wrist_sha256'] = ah(first['wrist_image'])
            initial['instruction'] = str(first['instruction'].item())
            initial['post_warmup_simulator_state_sha256'] = ah(np.load(folder/'initial_sim_state.npy',allow_pickle=False))
        assert initial==guard['actual']==guard['expected']==uniform.read(Path(case['canonical_start_reference']))
        timing = uniform.read(folder/'policy_timing.json')
        assert not timing['online_teacher'] and len(timing['seconds'])==row['action_chunks']
        assert all(np.isfinite(t) and t>=0 for t in timing['seconds'])
        rows.append(dict(row,source=FAMILY,GPU_job=job,checkpoint_step=step))
    record(m,step,arm,shard,status,rows,False)


def uniform_route(m):
    verification = uniform.BASE/'production_verified.json'
    if not verification.is_file():
        return 'await_uniform_selection'
    proof = uniform.read(verification)
    assert proof['train_entries']==20000 and proof['status']=='native_DINO_wrist_20000_fit_independently_verified'
    selected = proof['checkpoint']
    match = m['models']['uniform_wrist']['checkpoint']
    if selected['step']!=m['step']:
        return 'new_exact_uniform'
    assert selected['receipt']['sha256']==match['sha256']
    return 'reuse_uniform_original'


def reuse_uniform(step, shard):
    from v117_wrist_spatial.audit import verify_case

    m, protocol = checked(step)
    assert uniform_route(m)=='reuse_uniform_original'
    if not original.MANIFEST.is_file():
        return False
    old, old_protocol, plan, _ = original.checked_evaluation()
    assert old_protocol==protocol and old['cases']==m['case_ids']
    model = original.model(plan)
    assert model['step']==step and model['sha256']==m['models']['uniform_wrist']['checkpoint']['sha256']
    source = original.EVAL/'evaluation'/original.ARM/f'shard{shard}'/'status.json'
    if not source.is_file():
        return False
    raw = uniform.read(source)
    if raw['status']!='completed':
        return False
    assert raw['manifest_sha256']==old['identity_sha256'] and raw['IPC']['bitwise_equal_physical_actions']
    assert raw['renderer_preflight']['all_four_exact'] and raw['renderer_preflight']['policy_actions']==0
    contract = raw['inference_contract']
    assert contract['checkpoint_sha256']==model['sha256'] and contract['checkpoint_step']==step
    assert contract['teacher_absent'] and not contract['true_future_input'] and contract['frozen_actions_exact']
    cases = cases_for_shard(protocol,shard)
    assert [r['case_id'] for r in raw['results']]==[c['case_id'] for c in cases]
    rows = []
    for case, saved in zip(cases,raw['results'],strict=True):
        folder = original.OUTPUT/'rollouts'/case['suite']/case['case_id']
        row = verify_case(folder,case,model,old,raw['GPU_job'])
        assert row['success']==saved['success'] and row['steps']==saved['steps']
        rows.append(dict(row,arm='uniform_wrist',source='reused_exact_v117',original_arm=original.ARM))
    record(m,step,'uniform_wrist',shard,source,rows,True)
    return True


def summarize(step):
    manifest, protocol = checked(step)
    rows, provenance = [], {}
    for arm in ARMS:
        for shard in range(7):
            source = receipt(step,arm,shard)
            proof = uniform.read(source)
            assert proof['manifest_sha256']==manifest['identity_sha256'] and proof['arm']==arm
            assert proof['source_sha256']==sha(proof['source'])
            rows.extend(proof['rows'])
            provenance[str(source)] = sha(source)
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==280
    assert {r['case_id'] for r in rows}=={c['case_id'] for c in protocol['cases']}
    assert all(r['checkpoint_step']==step and r['checkpoint_sha256']==manifest['models'][r['arm']]['checkpoint']['sha256']
               and sha(r['metadata'])==r['metadata_sha256'] for r in rows)
    results = []
    for label in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        selected = [r for r in rows if r['category']==label or (label=='OOD' and r['suite']=='plus')]
        successes = Counter(r['arm'] for r in selected if r['success'])
        results.append(dict(category=label,successes={arm:successes[arm] for arm in ARMS},
                            **paired(selected,*ARMS),task_cluster_95pp=cluster_interval(selected,*ARMS)))
    output = endpoint(step)/'summary.json'
    assert not output.exists()
    write(output,dict(utc=now(),status='verified_280_identical_protocol_rollouts', step=step, results=results,
        manifest_sha256=manifest['identity_sha256'],provenance=provenance,rows=rows,
        scope='Exposed LIBERO-10/Long development cases, one training seed, identical checkpoints steps.'))
