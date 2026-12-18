"""Read-only component comparison, separate from the primary augmentation test."""
import csv
import datetime
import json
import os
from pathlib import Path
from .common import EV, ROOT, MODE, source_gate, read, sha
from v21.training_common import completed


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    _,_,source=source_gate()
    previous=ROOT/'alignment/v30/evaluation/evidence'
    old=read(previous/'summary.json');new=read(EV/'summary.json')
    completed(old['CPU_job'])
    assert old['new_valid_trials']==new['new_valid_trials']==40
    assert old['all40_pre_action_canonical_guards_passed'] and new['all40_pre_action_canonical_guards_passed']
    assert sha(previous/'by_case.csv')==source['sources'][str((previous/'by_case.csv').relative_to(ROOT))]
    def rows(path,setting):
        with path.open() as stream:
            records=[r for r in csv.DictReader(stream) if r['setting']==setting]
        assert len(records)==40 and len({r['case_id'] for r in records})==40
        for r in records:
            assert r['status']=='completed' and r['reset_cache_RNG_actions_verified']=='True'
            assert r['success'] in ['True','False']
        return {r['case_id']:r for r in records}
    a=rows(previous/'by_case.csv','sampled_visual_gradient_route');b=rows(EV/'by_case.csv',MODE)
    assert a.keys()==b.keys()
    pairs=[]
    for case in sorted(a):
        before,after=a[case],b[case]
        for key in ['task_index','suite','category','base_task_name','Plus_id','Plus_name','perturbation_suffix','optical_family','optical_severity']:
            assert before[key]==after[key],(case,key)
        for record,summary in [(before,old),(after,new)]:
            assert sha(record['metadata'])==summary['metadata_sha256'][record['metadata']]
        x,y=before['success']=='True',after['success']=='True'
        pairs.append(dict(case_id=case,task_index=int(after['task_index']),suite=after['suite'],category=after['category'],
            v30_success=x,v32_success=y,comparison='both_success' if x and y else 'both_failure' if not x and not y else 'gain' if y else 'loss',
            v30_steps=int(before['steps']),v32_steps=int(after['steps']),
            v30_checkpoint_sha256=before['checkpoint_sha256'],v32_checkpoint_sha256=after['checkpoint_sha256'],
            v30_metadata=before['metadata'],v32_metadata=after['metadata'],source='40 reused v30;40 already counted new v32; no additional rollouts'))
    aggregates=[]
    for suite in ['clean','plus']:
        selected=[p for p in pairs if p['suite']==suite]
        aggregates.append(dict(group=suite,cases=len(selected),v30_successes=sum(p['v30_success'] for p in selected),
            v32_successes=sum(p['v32_success'] for p in selected),gains=[p['case_id'] for p in selected if p['comparison']=='gain'],
            losses=[p['case_id'] for p in selected if p['comparison']=='loss']))
    with (EV/'paired_v30_target_component.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    result=dict(state='completed_v30_target_component_comparison',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_plan_sha256=source['identity_sha256'],
        old_summary_sha256=sha(previous/'summary.json'),new_summary_sha256=sha(EV/'summary.json'),aggregates=aggregates,
        new_rollouts_from_this_analysis=0,primary='versus matched augmentation-only, not this component comparison',
        limits='Adaptive seed0 exposed40 development; matched starts/noise rules, later states diverge. Fixed weight, target source changes total gradient/clip and optimizer consequences. Recovering earlier losses alone is not alignment benefit.',goal_achieved=False)
    with (EV/'v30_target_component.json').open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
