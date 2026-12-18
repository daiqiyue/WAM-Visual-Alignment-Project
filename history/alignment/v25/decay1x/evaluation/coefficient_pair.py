"""All40 fixed/schedule pairs, only after both actual strict development reports."""
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v21.training_common import completed
from v25.evaluation.common import EV as WEAK,selected_plan as weak_plan
from .common import EV,ROOT,read,sha,selected_plan,source_gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    weak=read(WEAK/'summary.json');strong=read(EV/'summary.json')
    for r in [weak,strong]:
        completed(r['CPU_job']);assert r['new_valid_trials']==40 and r['reused_valid_trials']==80
        assert r['all40_pre_action_canonical_guards_passed']
    import csv
    rows=[];values={};cases=selected_plan()['cases'];assert cases==weak_plan()['cases']
    for setting,folder,plan in [('coefficient1x',WEAK,weak_plan()),('coefficient_decay',EV,selected_plan())]:
        records=list(csv.DictReader((folder/'by_case.csv').open()))
        target='domain_adversarial' if setting=='coefficient1x' else 'domain_adversarial_decay'
        own=[r for r in records if r['setting']==target];assert len(own)==40
        summary=weak if setting=='coefficient1x' else strong
        for record in own:
            assert sha(record['metadata'])==summary['metadata_sha256'][record['metadata']]
            case=next(c for c in cases if c['case_id']==record['case_id'])
            row,value=audit_case(plan,plan['models'][0],Path(record['metadata']).parents[2],case)
            row.update(setting=setting,source='read-only already admitted native rollout; no new policy execution')
            rows.append(row);values[setting,case['case_id']]=value
    pairs=[paired(values['coefficient1x',c['case_id']],values['coefficient_decay',c['case_id']],c,'coefficient1x') for c in cases]
    training,old,source=source_gate();rates=[];differences=[]
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==old['category_display_map'][group]
    draws=np.random.default_rng(source['task_bootstrap']['seed']).integers(0,10,(source['task_bootstrap']['repeats'],10))
    for group in ['Clean','OOD','Light','Background','Sensor']:
        for setting in ['coefficient1x','coefficient_decay']:
            part=[r for r in rows if r['setting']==setting and member(r,group)];assert len(part)==(30 if group=='OOD' else 10)
            n=sum(r['success'] for r in part);rates.append(dict(group=group,setting=setting,successes=n,trials=len(part),rate=n/len(part)))
        part=[r for r in pairs if member(r,group)]
        delta=np.array([sum(int(r['method_success'])-int(r['control_success']) for r in part if r['task_index']==t) for t in range(10)])
        den=np.array([sum(r['task_index']==t for r in part) for t in range(10)]);samples=100*delta[draws].sum(1)/den[draws].sum(1)
        differences.append(dict(group=group,difference_pp=float(100*delta.sum()/den.sum()),
            gains=[r['case_id'] for r in part if r['comparison']=='gain'],losses=[r['case_id'] for r in part if r['comparison']=='loss'],
            descriptive_task_percentile2p5_pp=float(np.percentile(samples,2.5)),descriptive_task_percentile97p5_pp=float(np.percentile(samples,97.5))))
    for name,records in [('coefficient_by_case.csv',rows),('coefficient_paired.csv',pairs),('coefficient_rates.csv',rates)]:write_csv(EV/name,records)
    result=dict(state='completed_all40_single_factor_coefficient_pairs',CPU_job=os.environ['SLURM_JOB_ID'],
        fixed_summary_sha256=sha(WEAK/'summary.json'),decay_summary_sha256=sha(EV/'summary.json'),
        source_code_sha256=sha(__file__),rates=rates,paired_differences=differences,
        all40_initial_states_inputs_and_RNG_rules_paired=True,subsequent_trajectories_may_diverge=True,
        factor='only GRL feature coefficient_decay; same classifier loss/optimizer/main policy/data/LR/budget, independent common C0',
        new_rollouts=0,new_training_updates=0,formal_or_reserved=False,goal_achieved=False,
        scope='one adaptive development seed,10 task-init groups; not calibrated significance or an unseen robustness claim')
    with (EV/'coefficient_comparison.json').open('x') as f:json.dump(result,f,indent=2)
    print({k:v for k,v in result.items() if k in ['state','rates','paired_differences']})

if __name__=='__main__':main()
