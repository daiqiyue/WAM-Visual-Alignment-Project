"""Audit all actual80, preserve both paired gains and losses; no formal claims."""
import datetime
import json
import os
import subprocess
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from .common import BASE,HERE,MODES,sha,read,selected_plan

def account(job):
    raw=subprocess.check_output(['sacct','-j',job,'-n','-P','--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
    r=next(line.split('|') for line in raw.splitlines() if line.split('|')[0]==job)
    return dict(job_id=job,state=r[1],allocated_GPU_seconds=int(r[2]),exit_code=r[3])

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=selected_plan();target=HERE/'summary.json';assert not target.exists()
    jobs=read(BASE/'training_jobs/after_full.json')['jobs'];rows=[];values={}
    for model in plan['models']:
        mode=model['mode'];job=account(jobs[mode]['GPU']);assert job['state'] in ['COMPLETED','TIMEOUT']
        out=BASE/'outputs/native_eval5000_attempt0'/mode/'seed0';status=read(out/'status.json');restore=read(out/'checkpoint_restore_exact.json')
        assert restore['passed'] and restore['tensors']==336 and restore['checkpoint_step']==5000
        assert status['completed_trials']==40 and len(status['results'])==40
        assert status['status']=='completed' or job['state']=='TIMEOUT'
        for case in plan['cases']:
            row,value=audit_case(plan,model,out,case);row.update(model=mode,source='new v16 exposed development, fixed5000')
            rows.append(row);values[mode,case['case_id']]=value
    assert len(rows)==80 and len({(r['model'],r['case_id']) for r in rows})==80
    A,B=MODES;pairs=[]
    for case in plan['cases']:
        row=paired(values[A,case['case_id']],values[B,case['case_id']],case,A);row['method']=B;pairs.append(row)
    groups=['Clean','OOD','Light','Background','Sensor']
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    rates=[];differences=[]
    for mode in MODES:
        for group in groups:
            selected=[r for r in rows if r['model']==mode and member(r,group)];successes=sum(r['success'] for r in selected)
            rates.append(dict(model=mode,group=group,successes=successes,trials=len(selected),rate=successes/len(selected)))
    for group in groups:
        selected=[p for p in pairs if member(p,group)];tasks=sorted({p['task_index'] for p in selected})
        totals=np.asarray([[sum(int(p['method_success'])-int(p['control_success']) for p in selected if p['task_index']==t),sum(p['task_index']==t for p in selected)] for t in tasks])
        rng=np.random.default_rng(plan['task_bootstrap']['seed']);draw=rng.integers(0,len(tasks),size=(plan['task_bootstrap']['repeats'],len(tasks)));pooled=totals[draw].sum(axis=1)
        differences.append(dict(control=A,method=B,group=group,cases=len(selected),difference_pp=100*totals[:,0].sum()/totals[:,1].sum(),
            descriptive_task_percentile95_pp=np.percentile(100*pooled[:,0]/pooled[:,1],[2.5,97.5]).tolist(),
            gains=[p['case_id'] for p in selected if p['comparison']=='gain'],losses=[p['case_id'] for p in selected if p['comparison']=='loss']))
    costs=[account(read(BASE/'training_jobs/after_preflight.json')['jobs']['GPU'])]
    for stage in ['after_smoke','after_full']:
        source=read(BASE/f'training_jobs/{stage}.json')['jobs']
        costs.extend(account(source[mode]['GPU']) for mode in MODES)
    write_csv(HERE/'by_case.csv',rows);write_csv(HERE/'paired_cases.csv',pairs);write_csv(HERE/'success_rates.csv',rates)
    result=dict(status='completed80_valid_exposed_development_rollouts',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'],cases_sha256=plan['evaluation_cases_sha256'],new_valid_trials=80,unique_initial_cases=40,
        summary=rates,paired_differences=differences,new_GPU_accounting=costs,allocated_new_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs),
        formal_or_reserved=False,human_reviews=0,known_family_limit=plan['known_family_limit'],historical_reference_limit=plan['historical_reference_limit'],
        scope='One training seed, exposed fixed40 development cases per model, known-family augmentation; not full LIBERO-Plus',metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows})
    target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v16：固定5000步官方光学增强与memory对齐','',result['scope'],'','| 设置 | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        cells=[]
        for group in groups:
            r=next(r for r in rates if r['model']==mode and r['group']==group);cells.append(f'{r["successes"]}/{r["trials"]} ({100*r["rate"]:.1f}%)')
        lines.append('| '+mode+' | '+' | '.join(cells)+' |')
    lines+=['','两模型同5000更新、独立C0，唯一配对因素为memory辅助权重0与0.1。旧2000步成绩仅历史参考。',
        '同物理起点和随机规则配对，执行后状态自然分歧。全部原始失败保留；gain与loss均在paired_cases.csv。',
        '已知扰动家族训练和已暴露开发案例不能支持未见家族泛化或普遍显著性；loss改善也不等于控制改善。',
        '',json.dumps(differences,ensure_ascii=False,indent=2)]
    (HERE/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='metadata_sha256'},indent=2))

if __name__=='__main__':main()
