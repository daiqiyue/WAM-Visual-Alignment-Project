"""Submit one fresh-C0 decay run only after both locked development outcomes."""
from datetime import datetime, timezone
import json
import os
import subprocess
from ..common import HERE, ROOT, gate, read, sha, completed


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan, old = gate()
    contract = read(HERE/'evidence/decision_revision1_source_contract.json')
    for name, expected in contract['sources'].items():
        assert sha(ROOT/name) == expected, name
    smoke = read(HERE/'evidence/smoke_admission.json')
    assert smoke['passed'] and smoke['plan_sha256'] == plan['identity_sha256']
    assert smoke['early16_parent_trace_exact'] and smoke['actual_late_schedule_branch_tested']
    completed(smoke['CPU_job'])
    reports = []
    for package in ['v25', 'v25/strength3x']:
        path = ROOT/'alignment'/package/'evaluation/evidence/summary.json'
        result = read(path)
        completed(result['CPU_job'])
        assert result['status'] == 'completed40_new_plus80_reused_exposed_development'
        assert result['new_valid_trials'] == 40 and result['reused_valid_trials'] == 80
        assert result['valid_infrastructure_errors'] == 0 and not result['formal_or_reserved']
        priority = result['replication_priority']
        rule = priority['rule']
        recomputed = (priority['net_OOD_successes'] >= rule['minimum_net_OOD_gains']
                      and priority['net_positive_tasks'] >= rule['minimum_net_positive_tasks']
                      and priority['clean_difference_pp'] >= 0)
        assert priority['passed'] == recomputed
        reports.append(dict(package=package, summary_sha256=sha(path), CPU_job=result['CPU_job'],
                            replication_priority=priority, rates=result['summary']))
    selection = dict(checked_UTC=datetime.now(timezone.utc).isoformat(), CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], decision_source_sha256=sha(__file__),
        actual_early_and_late_admission_sha256=sha(HERE/'evidence/smoke_admission.json'),
        existing_locked_outcomes=reports, old_results_unchanged=True,
        final_or_reserved_used=False, goal_achieved=False)
    selection['new_full_eligible'] = not any(r['replication_priority']['passed'] for r in reports)
    with (HERE/'evidence/full_decision.json').open('x') as stream:
        json.dump(selection, stream, indent=2)
    if any(r['replication_priority']['passed'] for r in reports):
        selection.update(state='not_run_current_method_met_gate_prioritize_replication', new_GPU_jobs=0)
        (HERE/'evidence/full_decision_execution.json').write_text(json.dumps(selection, indent=2)+'\n')
        print(json.dumps(selection, indent=2))
        return
    assert all(not r['replication_priority']['passed'] for r in reports)
    record = dict(state='claiming_conditional_fresh_C0_full5000', CPU_decision=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], decision_sha256=sha(HERE/'evidence/full_decision.json'),
        qualification_GPU_seconds=smoke['GPU_allocation_seconds'], retained_updates=5000,
        initialization='independent released C0, never either completed model or smoke parameters',
        evaluation='same locked40 old development cases; prepare source-qualified dispatch during training',
        goal_achieved=False)
    path = HERE/'evidence/full_submission.json'
    with path.open('x') as stream:
        json.dump(record, stream, indent=2)

    def submit(arguments):
        job = subprocess.check_output(['sbatch', '--parsable'] + arguments, text=True).strip().split(';')[0]
        assert job.isdigit()
        return job

    record['GPU_job'] = submit(['--nodelist=compute-node', '--time=04:00:00',
        '--job-name=v25-decay-independent-C0-5000', '--export=ALL,V25_DECAY_PHASE=full', str(HERE/'run.sbatch')])
    path.write_text(json.dumps(record, indent=2)+'\n')
    record['CPU_admission_job'] = submit(['--dependency=afterok:'+record['GPU_job'],
        str(HERE/'admit.sbatch'), '--phase', 'full', '--jobs', record['GPU_job']])
    record['state'] = 'submitted_fresh_C0_full5000_not_completed'
    path.write_text(json.dumps(record, indent=2)+'\n')
    selection.update(state='both_existing_configs_failed_gate_new_single_schedule_ablation_submitted',
                     full_GPU_job=record['GPU_job'], full_CPU_admission=record['CPU_admission_job'])
    (HERE/'evidence/full_decision_execution.json').write_text(json.dumps(selection, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
