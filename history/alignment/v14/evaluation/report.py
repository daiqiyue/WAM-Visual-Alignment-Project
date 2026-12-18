"""All-case paired control audit; successes only after all120 valid rollouts."""
import datetime
import json
import os
import subprocess
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from .common import ROOT,BASE,HERE,MODES,sha,selected_plan


def account(job):
    raw=subprocess.check_output(['sacct','-j',job,'-n','-P','--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
    record=next(line for line in raw.splitlines() if line.split('|')[0]==job).split('|')
    return dict(job_id=job,state=record[1],GPU_seconds=int(record[2]),exit_code=record[3])


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=selected_plan();target=HERE/'summary.json';assert not target.exists()
    jobs=json.loads((HERE/'jobs.json').read_text());rows=[];values={};states=[];missing=[]
    for model in plan['models']:
        mode=model['mode'];out=BASE/'outputs/native_eval2000_attempt0'/mode/'seed0'
        state=account(jobs['jobs'][mode]);states.append(state)
        try:
            status=json.loads((out/'status.json').read_text());restore=json.loads((out/'checkpoint_restore_exact.json').read_text())
            assert restore['passed'] and restore['tensors']==336 and restore['checkpoint_step']==2000
            assert status['completed_trials']==40 and len(status['results'])==40
            assert state['state'] in ['COMPLETED','TIMEOUT']
            assert status['status']=='completed' or state['state']=='TIMEOUT'
            for case in plan['cases']:
                row,value=audit_case(plan,model,out,case);row.update(model=mode,source='new v14 single-seed exposed development')
                rows.append(row);values[mode,case['case_id']]=value
        except (FileNotFoundError,AssertionError) as error:
            missing.append(dict(mode=mode,Slurm_state=state['state'],error_type=type(error).__name__,scope='incomplete or invalid control audit; no policy outcome imputed'))
    if missing or len(rows)!=120:
        result=dict(status='incomplete_or_invalid_control_evaluation',CPU_job=os.environ['SLURM_JOB_ID'],missing_or_invalid=missing,
                    audited_rows=len(rows),accounting=states,success_rates=None,new_formal_results=0)
        target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));raise SystemExit(2)
    pairs=[]
    for control,method in plan['comparisons']:
        for case in plan['cases']:
            row=paired(values[control,case['case_id']],values[method,case['case_id']],case,control)
            row['method']=method;pairs.append(row)
    assert len(pairs)==120 and len({(r['model'],r['suite'],r['case_id']) for r in rows})==120
    groups=['Clean','OOD','Light','Background','Sensor']
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    summary=[];differences=[]
    for mode in MODES:
        for group in groups:
            group_rows=[r for r in rows if r['model']==mode and member(r,group)]
            successes=sum(r['success'] for r in group_rows);summary.append(dict(model=mode,group=group,successes=successes,trials=len(group_rows),rate=successes/len(group_rows)))
    for control,method in plan['comparisons']:
        for group in groups:
            selected=[p for p in pairs if p['control']==control and p['method']==method and member(p,group)]
            tasks=sorted({p['task_index'] for p in selected})
            totals=np.asarray([[sum(int(p['method_success'])-int(p['control_success']) for p in selected if p['task_index']==t),sum(p['task_index']==t for p in selected)] for t in tasks])
            rng=np.random.default_rng(plan['task_bootstrap']['seed']);draw=rng.integers(0,len(tasks),size=(plan['task_bootstrap']['repeats'],len(tasks)))
            pooled=totals[draw].sum(axis=1);samples=100*pooled[:,0]/pooled[:,1]
            differences.append(dict(control=control,method=method,group=group,cases=len(selected),task_clusters=len(tasks),
                difference_pp=100*sum(int(p['method_success'])-int(p['control_success']) for p in selected)/len(selected),
                descriptive_task_percentile95_pp=np.percentile(samples,[2.5,97.5]).tolist(),
                gains=[p['case_id'] for p in selected if p['comparison']=='gain'],losses=[p['case_id'] for p in selected if p['comparison']=='loss']))
    write_csv(HERE/'by_case.csv',rows);write_csv(HERE/'paired_cases.csv',pairs);write_csv(HERE/'success_rates.csv',summary)
    training=json.loads((BASE/'training_summary.json').read_text());cache_jobs=json.loads((BASE/'paired_data/render_jobs.json').read_text())
    cache_cost=[account(job) for job in cache_jobs['jobs'].values()]
    result=dict(status='completed_three_policy120_valid_development_rollouts',checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                CPU_job=os.environ['SLURM_JOB_ID'],protocol_sha256=plan['protocol_sha256'],selected_plan_sha256=plan['identity_sha256'],
                valid_trials=120,unique_initial_cases=40,paired_comparisons=120,summary=summary,paired_differences=differences,
                control_accounting=states,allocated_control_GPU_seconds=sum(s['GPU_seconds'] for s in states),
                allocated_training_GPU_seconds=training['actual_unique_training_GPU_seconds'],image_cache_accounting=cache_cost,
                allocated_image_cache_GPU_seconds=sum(s['GPU_seconds'] for s in cache_cost),
                cost_scope='This v14 training/image-cache/control run; earlier diagnostic failures retained separately, not whole-project cost',
                inference_teacher=False,inference_auxiliary_hooks=False,inference_new_renderer_input=False,
                formal_or_reserved=False,human_reviews=0,
                scope='One seed, fixed exposed development40; no training-seed or unseen-perturbation uncertainty. Not full LIBERO-Plus.',
                metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows})
    target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v14 actual fixed2000 development results','',result['scope'],'','| Model | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        cells=[]
        for group in groups:
            row=next(r for r in summary if r['model']==mode and r['group']==group);cells.append(f'{row["successes"]}/{row["trials"]} ({100*row["rate"]:.1f}%)')
        lines.append('| '+mode+' | '+' | '.join(cells)+' |')
    lines+=['','The three policies share starts and RNG rules, not whole trajectories. Step-limit failures are retained; no valid failure was rerun.','',
            'The background-augmentation baseline isolates data augmentation within the new-render domain. Readout alignment must be compared with that baseline. Old LeRobot-domain results cannot isolate the auxiliary effect.','',
            'Task-bootstrap intervals are descriptive for these fixed cases and one training seed. Representation loss, action changes, or a small success-count difference do not establish general robustness.','',
            'All case videos and raw successes/failures are linked in by_case.csv; gains and losses are both retained in paired_cases.csv. There was no human video review recorded by this script.']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['metadata_sha256','summary','paired_differences']},indent=2))


if __name__=='__main__':main()
