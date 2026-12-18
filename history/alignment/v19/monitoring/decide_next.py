"""CPU-only, pre-score development decision; never submits training or evaluation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import datetime

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'alignment/v19'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    policy=read(BASE/'next_decision_policy.json')
    payload={k:v for k,v in policy.items() if k!='identity_sha256'}
    assert hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()==policy['identity_sha256']
    for name,expected in policy['sources'].items():assert sha(ROOT/name)==expected,name
    destination=BASE/'next_decision.json'
    if destination.exists():
        print(json.dumps(dict(state='existing_immutable_decision',path=str(destination),sha256=sha(destination))))
        return
    target=BASE/'evaluation/summary.json'
    if not target.exists():
        print(json.dumps(dict(state='pending_original40_valid_development_results',new_training_submitted=False,
                             policy_sha256=policy['identity_sha256'],decision=None)))
        return
    result=read(target)
    assert result['status']=='completed40_new_plus80_reused_exposed_development'
    assert result['training_plan_sha256']==policy['training_plan_sha256']
    assert result['evaluation_source_sha256']==policy['evaluation_source_sha256']
    assert result['new_valid_trials']==40 and result['reused_valid_trials']==80
    assert result['valid_infrastructure_errors']==0 and not result['formal_or_reserved']
    accounting=subprocess.check_output(['sacct','-n','-P','-j',result['CPU_job'],'--format=JobID,State,ExitCode'],text=True)
    job=next(row.split('|') for row in accounting.splitlines() if row.split('|')[0]==result['CPU_job'])
    if job[1]!='COMPLETED':
        print(json.dumps(dict(state='pending_actual_CPU_report_job_completion',CPU_job=result['CPU_job'],observed_state=job[1],decision=None)))
        return
    assert job[2]=='0:0'
    rates={(r['setting'],r['group']):r for r in result['summary']}
    method=policy['method'];control=policy['control']
    mclean=rates[method,'Clean'];mood=rates[method,'OOD'];cclean=rates[control,'Clean'];cood=rates[control,'OOD']
    assert cclean['successes']==9 and cclean['trials']==10 and cood['successes']==21 and cood['trials']==30
    assert mclean['trials']==10 and mood['trials']==30
    with (BASE/'evaluation/paired_cases.csv').open() as stream:
        pairs=[r for r in csv.DictReader(stream) if r['comparison_factor']=='lower_weight_vs_no_Theia' and r['suite']=='plus']
    assert len(pairs)==len({r['case_id'] for r in pairs})==30
    def boolean(value):
        assert value in ['True','False','1','0'],value
        return value in ['True','1']
    deltas={task:0 for task in range(10)};gains=[];losses=[]
    for row in pairs:
        delta=int(boolean(row['method_success']))-int(boolean(row['control_success']))
        deltas[int(row['task_index'])]+=delta
        if delta>0:gains.append(row['case_id'])
        if delta<0:losses.append(row['case_id'])
    net=mood['successes']-cood['successes'];assert sum(deltas.values())==len(gains)-len(losses)==net
    positive_tasks=[t for t,d in deltas.items() if d>0]
    thresholds=policy['replication_trigger']
    replicate=(net>=thresholds['minimum_net_OOD_gains'] and mclean['successes']>=cclean['successes']
               and len(positive_tasks)>=thresholds['minimum_net_positive_tasks'])
    if not replicate:
        probe=read(BASE/'diagnostics/fixed_C0_target_probe/CPU_admission.json')
        assert probe['passed'] and probe['exact_C0_comparisons']==46
    decision=dict(state='completed_predeclared_development_decision_not_goal_completion',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),policy_sha256=policy['identity_sha256'],
        report_sha256=sha(target),method=method,control=control,clean_successes=mclean['successes'],clean_trials=10,
        OOD_successes=mood['successes'],OOD_trials=30,net_OOD_gains=net,gains=gains,losses=losses,
        net_positive_tasks=positive_tasks,replication_trigger_met=replicate,
        selected_next_action='replicate_locked_Theia_tenth_seed1_seed2' if replicate else 'fixed_C0_target_single_seed_controlled_trial',
        next_training_submitted=False,goal_completion_proven=False,reserved140='not_run',
        limits='A priority rule on exposed development, not statistical significance or completion. Future source/data/restore gates still required; no training submitted by this script.')
    with destination.open('x') as stream:stream.write(json.dumps(decision,indent=2)+'\n')
    print(json.dumps(decision,indent=2))


if __name__=='__main__':
    main()
