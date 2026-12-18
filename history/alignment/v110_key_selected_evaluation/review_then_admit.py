"""Review actual selected clean rollouts and release only the locked Plus cases."""
import csv
import os
from pathlib import Path

from v33.common import now, sha, write
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v117_wrist_spatial.production import checked_plan as wrist_plan, reserve

from .admit_ood import main as original_admission
from .audit import check_trial, read
from .common import BASE, checked_plan
from .inference import ARMS, pinned_model


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not (BASE/'OOD_admission.json').exists()
    execution, protocol = checked_plan()
    completion = read(BASE/'clean_completed.json')
    assert completion['status'] == 'completed_clean_action_key_selected_development_CPU_verified'
    assert sha(completion['summary']) == completion['sha256']
    summary = read(completion['summary'])
    assert summary['valid_rollouts'] == 60 and summary['protocol_sha256'] == protocol['identity_sha256']
    with (BASE/'clean_results/rollouts.csv').open(newline='') as stream:
        saved = {(r['arm'], r['case_id']): r for r in csv.DictReader(stream)}
    scope = protocol['cases'][:20]
    assert len(saved) == 60 and {c['suite'] for c in scope} == {'clean'}
    selected, findings = {}, []
    for arm in ARMS:
        _, model = pinned_model(arm)
        selected[arm] = dict(step=model['step'], sha256=model['sha256'])
        status = BASE/'evaluation'/arm/'shard0/status.json'
        observed = read(status)
        proof = next(record for record in summary['provenance'] if record['arm'] == arm)
        assert sha(status) == proof['status_sha256'] and observed['status'] == 'completed'
        assert observed['renderer_probe']['all_four_exact'] and observed['IPC']['bitwise_equal_physical_actions']
        contract = status.parent/'inference_contract.json'
        assert sha(contract) == proof['inference_sha256']
        c = read(contract)
        assert c['checkpoint_sha256'] == model['sha256'] and c['checkpoint_step'] == model['step']
        assert c['original_native784_retained'] and c['teacher_objects_absent'] and not c['online_teacher']
        for case in scope:
            r = saved[arm, case['case_id']]
            actual = check_trial(Path(r['metadata']).parent, case, model, protocol['identity_sha256'])
            assert r['metadata_sha256'] == actual['metadata_sha256'] and int(r['success']) == actual['success']
            findings.append(dict(arm=arm, case_id=case['case_id'], success=actual['success'],
                                 termination_reason=actual['termination_reason'], metadata_sha256=actual['metadata_sha256']))
    assert len(findings) == 60
    with storage_snapshot_lock():
        committed = reserve(wrist_plan())
    review = dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], reviewer='AI, not human', all60_outcomes_and_deployment_contracts_reviewed=True,
                  approved_to_run_prelocked_OOD=True, summary_sha256=completion['sha256'], selected_models=selected,
                  execution_plan_sha256=execution['identity_sha256'], fixed_clean_cases_reviewed=findings,
                  all_active_storage_commitments=committed, changed_case_list=False, outcome_used_for_selection=False)
    path = BASE/'clean_review.json'
    assert not path.exists()
    write(path, review)
    original_admission()


if __name__ == '__main__':
    main()
