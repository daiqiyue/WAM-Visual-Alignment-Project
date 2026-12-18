"""Audit160 new and reuse80 seed0 trials; report every seed and paired gain/loss."""
import datetime
import json
import os
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v16.evaluation.report import account
from v16.evaluation.common import selected_plan as seed0_plan
from .common import ROOT,BASE,HERE,MODES,sha,read,selected_plan

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=selected_plan();target=HERE/'summary.json';assert not target.exists()
    jobs=read(BASE/'training_jobs/after_full.json')['jobs'];rows=[];values={};costs=[]
    for model in plan['models']:
        mode,seed=model['mode'],model['training_seed'];job=account(jobs[f'{mode}_seed{seed}']['GPU'])
        assert job['state'] in ['COMPLETED','TIMEOUT'];costs.append(job)
        out=BASE/'outputs/native_eval5000_attempt0'/mode/f'seed{seed}';status=read(out/'status.json');restore=read(out/'checkpoint_restore_exact.json')
        assert restore['passed'] and restore['tensors']==336 and restore['checkpoint_step']==5000
        assert status['training_seed']==seed and status['completed_trials']==40 and len(status['results'])==40
        assert status['status']=='completed' or job['state']=='TIMEOUT'
        for case in plan['cases']:
            row,value=audit_case(plan,model,out,case);row.update(model=mode,training_seed=seed,source='new v17 fixed-recipe exposed development')
            rows.append(row);values[seed,mode,case['case_id']]=value
    assert len(rows)==160
    old=seed0_plan();oldproof=read(ROOT/'alignment/v16/evaluation/summary.json')
    assert oldproof['status']=='completed80_valid_exposed_development_rollouts' and old['cases']==plan['cases']
    for name,expected in oldproof['metadata_sha256'].items():assert sha(name)==expected,name
    for model in old['models']:
        mode=model['mode'];out=ROOT/'alignment/v16/outputs/native_eval5000_attempt0'/mode/'seed0'
        for case in old['cases']:
            row,value=audit_case(old,model,out,case);row.update(model=mode,training_seed=0,source='reused unchanged v16 seed0; no new rollout')
            rows.append(row);values[0,mode,case['case_id']]=value
    assert len(rows)==240 and len({(r['training_seed'],r['model'],r['case_id']) for r in rows})==240
    A,B=MODES;pairs=[]
    for seed in [0,1,2]:
        for case in plan['cases']:
            pair=paired(values[seed,A,case['case_id']],values[seed,B,case['case_id']],case,A)
            pair.update(method=B,training_seed=seed);pairs.append(pair)
    # Same case across training seeds must also start from identical physical/input state.
    for mode in MODES:
        for case in plan['cases']:
            for seed in [1,2]:
                a,b=values[0,mode,case['case_id']],values[seed,mode,case['case_id']]
                assert np.array_equal(a['state'],b['state']) and a['inputs']==b['inputs']
    groups=['Clean','OOD','Light','Background','Sensor']
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    rates=[];differences=[]
    for seed in [0,1,2,'pooled']:
        for mode in MODES:
            for group in groups:
                part=[r for r in rows if r['model']==mode and (seed=='pooled' or r['training_seed']==seed) and member(r,group)]
                n=sum(r['success'] for r in part);rates.append(dict(model=mode,training_seed=seed,group=group,successes=n,trials=len(part),rate=n/len(part)))
        for group in groups:
            part=[p for p in pairs if (seed=='pooled' or p['training_seed']==seed) and member(p,group)]
            delta=sum(int(p['method_success'])-int(p['control_success']) for p in part)
            differences.append(dict(training_seed=seed,group=group,cases=len(part),difference_pp=100*delta/len(part),
                gains=[f"seed{p['training_seed']}:{p['case_id']}" for p in part if p['comparison']=='gain'],
                losses=[f"seed{p['training_seed']}:{p['case_id']}" for p in part if p['comparison']=='loss']))
    trainjobs=read(BASE/'training_jobs/after_preflight.json')['jobs']
    for seed in [1,2]:
        stage=trainjobs[f'seed{seed}'];costs.append(account(stage['smoke_GPU']))
        for mode in MODES:costs.append(account(stage[mode]['GPU']))
    write_csv(HERE/'by_case.csv',rows);write_csv(HERE/'paired_cases.csv',pairs);write_csv(HERE/'success_rates.csv',rates)
    result=dict(status='completed160_new_plus80_reused_valid_development_rollouts',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'],cases_sha256=plan['evaluation_cases_sha256'],new_valid_trials=160,reused_valid_trials=80,unique_case_specs=40,
        training_seeds=[0,1,2],summary=rates,paired_differences=differences,new_GPU_accounting=costs,allocated_new_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs),
        previous_v16_allocated_GPU_seconds=oldproof['allocated_new_GPU_seconds'],formal_or_reserved=False,human_reviews=0,
        known_family_limit=plan['known_family_limit'],scope=plan['scope'],all120_within_seed_AB_starts_exact=True,all160_across_seed_case_starts_exact=True,
        inference='Three training seeds on the same40 cases are not120 independent physical cases; exposed selection remains development. No automatic extension or reserved140 execution.',
        metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows})
    target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v17 fixed-recipe seed replication','',plan['scope'],'','| Seed | Model | Clean | OOD | Light | Background | Sensor |','|---|---|---:|---:|---:|---:|---:|']
    for seed in [0,1,2,'pooled']:
        for mode in MODES:
            cells=[]
            for group in groups:
                r=next(r for r in rates if r['model']==mode and r['training_seed']==seed and r['group']==group);cells.append(f'{r["successes"]}/{r["trials"]} ({100*r["rate"]:.1f}%)')
            lines.append('| '+str(seed)+' | '+mode+' | '+' | '.join(cells)+' |')
    lines += ['',result['inference'],'','All paired gains AND losses are retained in paired_cases.csv. Real520 failures are not rerun to improve scores.','',json.dumps(differences,indent=2)]
    (HERE/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['metadata_sha256','summary']},indent=2))
if __name__=='__main__':main()
