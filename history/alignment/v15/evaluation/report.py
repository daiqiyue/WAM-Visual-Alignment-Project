"""Audit new40, reuse all120 parent results and retain paired gains AND losses."""
import datetime
import json
import os
import subprocess
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v14.evaluation_overlap.common import execution_view
from .common import BASE,PARENT,HERE,MODES,sha,read,selected_plan


def account(job):
    raw=subprocess.check_output(['sacct','-j',job,'-n','-P','--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
    row=next(line for line in raw.splitlines() if line.split('|')[0]==job).split('|')
    return dict(job_id=job,state=row[1],allocated_GPU_seconds=int(row[2]),exit_code=row[3])


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=selected_plan();parent=execution_view(require_all=True);target=HERE/'summary.json';assert not target.exists()
    proof=read(PARENT/'evaluation_overlap/summary.json');assert proof['valid_trials']==120
    assert sha(PARENT/'evaluation_overlap/summary.json')==plan['parent_result_sha256']
    for path,expected in proof['metadata_sha256'].items():assert sha(path)==expected
    assert plan['cases']==parent['cases'] and plan['evaluation_cases_sha256']==parent['cases_sha256']
    rows=[];values={};newmode=MODES[0]
    jobs=read(BASE/'training_jobs/after_full.json');evaluation=account(jobs['jobs']['GPU'])
    assert evaluation['state'] in ['COMPLETED','TIMEOUT']
    for source,models,layout in [(parent,parent['models'],PARENT),(plan,plan['models'],BASE)]:
        for model in models:
            mode=model['mode'];out=layout/'outputs/native_eval2000_attempt0'/mode/'seed0'
            status=read(out/'status.json');restore=read(out/'checkpoint_restore_exact.json')
            assert restore['passed'] and restore['tensors']==336 and restore['checkpoint_step']==2000
            assert status['completed_trials']==40 and len(status['results'])==40
            assert status['status']=='completed' or (mode==newmode and evaluation['state']=='TIMEOUT')
            for case in source['cases']:
                row,value=audit_case(source,model,out,case)
                row.update(model=mode,source='new v15 development' if mode==newmode else 'reused completed v14 development; no new rollout')
                rows.append(row);values[mode,case['case_id']]=value
    assert len(rows)==160 and len({(r['model'],r['case_id']) for r in rows})==160
    A,B,C=[m['mode'] for m in parent['models']];D=newmode
    comparisons=[(A,D),(C,D),(B,C),(A,B)];pairs=[]
    for control,method in comparisons:
        for case in plan['cases']:
            row=paired(values[control,case['case_id']],values[method,case['case_id']],case,control)
            row['method']=method;pairs.append(row)
    groups=['Clean','OOD','Light','Background','Sensor']
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    rates=[];differences=[];interactions=[]
    for mode in [A,B,C,D]:
        for group in groups:
            selected=[r for r in rows if r['model']==mode and member(r,group)];successes=sum(r['success'] for r in selected)
            rates.append(dict(model=mode,group=group,successes=successes,trials=len(selected),rate=successes/len(selected)))
    for control,method in comparisons:
        for group in groups:
            selected=[p for p in pairs if p['control']==control and p['method']==method and member(p,group)]
            tasks=sorted({p['task_index'] for p in selected})
            totals=np.asarray([[sum(int(p['method_success'])-int(p['control_success']) for p in selected if p['task_index']==t),sum(p['task_index']==t for p in selected)] for t in tasks])
            rng=np.random.default_rng(plan['task_bootstrap']['seed']);draw=rng.integers(0,len(tasks),size=(plan['task_bootstrap']['repeats'],len(tasks)))
            pooled=totals[draw].sum(axis=1)
            differences.append(dict(control=control,method=method,group=group,cases=len(selected),
                difference_pp=100*totals[:,0].sum()/totals[:,1].sum(),descriptive_task_percentile95_pp=np.percentile(100*pooled[:,0]/pooled[:,1],[2.5,97.5]).tolist(),
                gains=[p['case_id'] for p in selected if p['comparison']=='gain'],losses=[p['case_id'] for p in selected if p['comparison']=='loss']))
    for group in groups:
        selected=[case for case in plan['cases'] if member(case,group)];delta=[]
        for case in selected:
            key=case['case_id'];outcome=lambda mode:int(values[mode,key]['success'])
            delta.append((outcome(C)-outcome(B))-(outcome(D)-outcome(A)))
        interactions.append(dict(group=group,description='(background readout minus background no-readout) minus (photometric readout minus photometric no-readout)',
            difference_of_differences_pp=100*sum(delta)/len(delta),scope='Descriptive post-v14 adaptive design; single training seed'))
    write_csv(HERE/'by_case.csv',rows);write_csv(HERE/'paired_cases.csv',pairs);write_csv(HERE/'success_rates.csv',rates)
    costs=[account(read(BASE/'training_jobs'/name)['jobs']['GPU']) for name in ['after_preflight.json','after_smoke.json','after_full.json']]
    result=dict(status='completed_new40_and_reused120_valid_development_rollouts',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=plan['identity_sha256'],
        parent_result_sha256=plan['parent_result_sha256'],cases_sha256=plan['evaluation_cases_sha256'],new_valid_trials=40,reused_valid_trials=120,
        unique_model_case_records=160,unique_initial_cases=40,summary=rates,paired_differences=differences,descriptive_interactions=interactions,
        new_GPU_accounting=costs,allocated_new_GPU_seconds=sum(row['allocated_GPU_seconds'] for row in costs),
        formal_or_reserved=False,human_reviews=0,scope='One seed, fixed exposed40 development cases; adaptive after v14; not full LIBERO-Plus',
        metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows})
    target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v15：光度增强＋读取对齐的实际闭环结果','',result['scope'],'',
           '| 设置 | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for mode in [A,B,C,D]:
        cells=[]
        for group in groups:
            row=next(r for r in rates if r['model']==mode and r['group']==group)
            cells.append(f'{row["successes"]}/{row["trials"]} ({100*row["rate"]:.1f}%)')
        lines.append('| '+mode+' | '+' | '.join(cells)+' |')
    lines+=['','仅D为新增40rollout，A/B/C共120条复用v14。全部固定2000步、独立C0初始化；同起点及随机规则配对，后续状态自然分歧。',
        '','本实验在查看v14开发结果后制定，不能当作未见测试；一个seed和40个固定开发起点不足以宣称普遍显著性。学习到对齐目标或loss下降不等于鲁棒性提高。',
        '','逐案例、配对收益与损失均保留在by_case.csv和paired_cases.csv；未因真实520步失败重跑。不包含新增人类录像审阅。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['metadata_sha256','summary','paired_differences']},indent=2))


if __name__=='__main__':main()
