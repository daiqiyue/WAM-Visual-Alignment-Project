"""Audit every new80/reused80 case and the four matched seed0 factorial settings."""
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v16.evaluation.report import account
from v16.evaluation.common import selected_plan as old_plan
from .common import ROOT,BASE,HERE,MODES,OLD_MODES,selected_plan,read,sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan=selected_plan();target=HERE/'summary.json';assert not target.exists()
    jobs=read(HERE/'jobs.json')['jobs'];rows=[];values={};costs=[]
    for model in plan['models']:
        mode=model['mode'];record=account(jobs[mode]['GPU']);assert record['state'] in ['COMPLETED','TIMEOUT'];costs.append(record)
        out=BASE/'outputs/native_eval5000_attempt0'/mode/'seed0';status=read(out/'status.json');restore=read(out/'checkpoint_restore_exact.json')
        assert status['completed_trials']==40 and len(status['results'])==40
        assert status['status']=='completed' or record['state']=='TIMEOUT'
        assert restore['passed'] and restore['tensors']==340 and restore['loss_only_head_removed_after_restore']
        for case in plan['cases']:
            row,value=audit_case(plan,model,out,case);row.update(model=mode,training_seed=0,source='new v18 fixed5000 exposed development')
            rows.append(row);values[mode,case['case_id']]=value
    previous=old_plan();oldproof=read(ROOT/'alignment/v16/evaluation/summary.json')
    assert previous['cases']==plan['cases'] and oldproof['new_valid_trials']==80
    for name,value in oldproof['metadata_sha256'].items():assert sha(name)==value,name
    for model in previous['models']:
        mode=model['mode'];out=ROOT/'alignment/v16/outputs/native_eval5000_attempt0'/mode/'seed0'
        for case in previous['cases']:
            row,value=audit_case(previous,model,out,case);row.update(model=mode,training_seed=0,source='reused unchanged v16 seed0 after proven zero_teacher parity')
            rows.append(row);values[mode,case['case_id']]=value
    assert len(rows)==160 and len(values)==160
    order=['native_official_aug','native_official_memory',*MODES]
    comparisons=[('Theia_without_memory','native_official_aug',MODES[0]),('Theia_with_memory','native_official_memory',MODES[1]),
                 ('Memory_without_Theia','native_official_aug','native_official_memory'),('Memory_with_Theia',MODES[0],MODES[1])]
    pairs=[]
    for label,A,B in comparisons:
        for case in plan['cases']:
            record=paired(values[A,case['case_id']],values[B,case['case_id']],case,A)
            record.update(comparison_factor=label,method=B,training_seed=0);pairs.append(record)
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    groups=['Clean','OOD','Light','Background','Sensor'];rates=[];differences=[]
    for mode in order:
        for group in groups:
            part=[r for r in rows if r['model']==mode and member(r,group)]
            n=sum(r['success'] for r in part);rates.append(dict(model=mode,training_seed=0,group=group,successes=n,trials=len(part),rate=n/len(part)))
    rng=np.random.default_rng(20261118);tasks=list(range(10));draws=rng.integers(0,10,(20000,10))
    for label,A,B in comparisons:
        for group in groups:
            part=[p for p in pairs if p['comparison_factor']==label and member(p,group)]
            deltas=np.array([sum(int(p['method_success'])-int(p['control_success']) for p in part if p['task_index']==t) for t in tasks],dtype=float)
            den=np.array([sum(p['task_index']==t for p in part) for t in tasks],dtype=float);assert np.all(den>0)
            samples=100*deltas[draws].sum(1)/den[draws].sum(1)
            differences.append(dict(comparison_factor=label,group=group,control=A,method=B,cases=len(part),difference_pp=100*sum(deltas)/sum(den),
                                    descriptive_task_percentile2p5_pp=float(np.percentile(samples,2.5)),descriptive_task_percentile97p5_pp=float(np.percentile(samples,97.5)),
                                    gains=[p['case_id'] for p in part if p['comparison']=='gain'],losses=[p['case_id'] for p in part if p['comparison']=='loss']))
    trainjobs=read(BASE/'training_jobs/after_preflight.json')['jobs']
    for mode in MODES:
        for key in ['smoke_GPU','full_GPU']:costs.append(account(trainjobs[mode][key]))
    assert len({x['job_id'] for x in costs})==6
    extra=[]
    for path in ['teacher_CPU_admission.json','full_teacher_CPU_admission.json','calibration_CPU_admission.json']:
        proof=read(BASE/path);extra.append(dict(job_id=proof['GPU_job'],allocated_GPU_seconds=proof['allocated_GPU_seconds'],scope=path))
    deployment=read(HERE/'deployment_check_summary.json');extra.append(account(deployment['GPU_job']))
    assert len({x['job_id'] for x in costs+extra})==10
    write_csv(HERE/'by_case.csv',rows);write_csv(HERE/'paired_cases.csv',pairs);write_csv(HERE/'success_rates.csv',rates);write_csv(HERE/'paired_differences.csv',differences)
    result=dict(status='completed80_new_plus80_reused_valid_seed0_factorial_rollouts',CPU_job=os.environ['SLURM_JOB_ID'],
                checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=plan['identity_sha256'],
                evaluation_source_sha256=plan['evaluation_source_sha256'],cases_sha256=plan['evaluation_cases_sha256'],
                new_valid_trials=80,reused_valid_trials=80,training_seed=0,unique_case_specs=40,task_initialization_groups=10,
                summary=rates,paired_differences=differences,all_four_comparison_starts_exact=True,
                model_GPU_accounting=costs,extra_GPU_accounting=extra,total_new_v18_GPU_seconds=sum(x['allocated_GPU_seconds'] for x in costs+extra),
                reused_v16_GPU_seconds_separate=oldproof['allocated_new_GPU_seconds'],
                metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows},human_reviews=0,formal_or_reserved=False,goal_achieved=False,
                limits='Single training seed, exposed40 cases/10 task-init groups, known augmentation families, not full LIBERO-Plus or unseen family/state proof. Same starts/RNG rules, later trajectories diverge. Auxiliary head changes gradient clipping; no single-loss causal claim.')
    target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v18：已完成的单seed 2×2开发比较','','| Model | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for mode in order:
        cells=[]
        for group in groups:
            x=next(x for x in rates if x['model']==mode and x['group']==group);cells.append(f'{x["successes"]}/{x["trials"]} ({100*x["rate"]:.1f}%)')
        lines.append('| '+mode+' | '+' | '.join(cells)+' |')
    lines+=['',result['limits'],'','全部case gains与losses、来源与视频保留CSV。区间是固定20000次task组描述性重采样，不是单seed的普遍显著性保证。新80和旧80不构成160个独立初始化。原v17三seed不得当成两个新方法的重复数。',
            '',f"本轮新GPU费用合计{result['total_new_v18_GPU_seconds']}秒；两次教师缓存、校准、部署入口检查单列且各计一次。旧v16的{oldproof['allocated_new_GPU_seconds']}秒另列。新semantic head训练参与原global clip1、恢复后移除，不在线运行教师。",'', '这个脚本不根据成绩启动续训、选择checkpoint、改权重或打开140预留。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['metadata_sha256','summary','paired_differences']},indent=2))


if __name__=='__main__':main()
