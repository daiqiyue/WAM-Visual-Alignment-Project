"""Freeze evaluation code, cases and actual deployment proof before any outcome."""
import datetime
import json
import subprocess
from .common import ROOT,BASE,HERE,MODES,load_plan,read,sha,digest


def main():
    training=load_plan();target=HERE/'source_plan.json';assert not target.exists()
    proof=read(HERE/'deployment_check_summary.json')
    assert proof['status']=='completed_real_native_loss_head_removal_check'
    assert len(proof['models'])==2 and {r['mode'] for r in proof['models']}==set(MODES)
    assert all(r['exact_saved_smoke_actions_after_removal'] and r['loss_head_removed'] and not r['online_teacher'] and not r['target_cache_loaded'] for r in proof['models'])
    check=read(HERE/'deployment_check_plan.json')
    assert digest({k:v for k,v in check.items() if k!='identity_sha256'})==proof['plan_sha256']==check['identity_sha256']
    for name,expected in check['sources'].items():assert sha(ROOT/name)==expected,name
    raw=subprocess.check_output(['sacct','-j',proof['GPU_job'],'-n','-P','--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
    record=next(x.split('|') for x in raw.splitlines() if x.split('|')[0]==proof['GPU_job'])
    assert record[1]=='COMPLETED' and record[3]=='0:0'
    sources=dict(training['sources'])
    for path in [*sorted(HERE.glob('*.py')),*sorted(HERE.glob('*.sbatch')),HERE/'deployment_check_plan.json',HERE/'deployment_check_summary.json',BASE/'training_plan.json',ROOT/'alignment/v16/evaluation/summary.json']:
        sources[str(path.relative_to(ROOT))]=sha(path)
    assert training['evaluation_cases']==read(ROOT/'alignment/v16/training_plan.json')['evaluation_cases']
    value=dict(status='frozen_before_new_closedloop_outcomes',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               training_plan_sha256=training['identity_sha256'],cases_sha256=training['evaluation_cases_sha256'],sources=sources,
               new_rollouts=80,reused_reference_rollouts=80,trials_per_model=40,new_modes=list(MODES),training_seed=0,
               selection='Both predeclared final5000 only after full340 restore and native inference admission; exact old exposed40, no outcome filtering',
               deployment_GPU_job=proof['GPU_job'],deployment_allocated_GPU_seconds=int(record[2]),deployment_checked_step=16,
               final5000_restore='required in each real evaluation, not inferred from step16 proof',
               task_bootstrap=dict(repeats=20000,seed=20261118,unit='10 task-init groups; one training seed; descriptive percentiles only'),
               policy=dict(seed=7,chunk=8,step_limit=520,reset_counter_cache_RNG_each_trial=True),
               limits='Exposed development subset; known optical families; not full LIBERO-Plus or unseen family proof; no v3-final/reserved140',
               online_teacher=False,loss_only_projector='Restore all340 then remove4 before native policy',
               no_auto_extensions_or_reweighting=True,goal_achieved=False)
    value['identity_sha256']=digest(value);target.write_text(json.dumps(value,indent=2)+'\n')
    (HERE/'jobs').mkdir(exist_ok=True)
    print(json.dumps({k:v for k,v in value.items() if k!='sources'},indent=2))


if __name__=='__main__':main()
