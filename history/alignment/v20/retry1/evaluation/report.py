"""Audit40 new and40 reused cases; actual control benefit and complete costs."""
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v16.evaluation.report import account
from v16.evaluation.common import selected_plan as old_plan
from .common import ROOT,BASE,HERE,MODE,selected_plan,source_gate,shard_out,model_out,read,sha
from .plots import ORDER,LABELS,GROUPS,plot


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert not (HERE/'summary.json').exists()
    plan=selected_plan();_,source=source_gate();jobs=read(HERE/'jobs.json')['jobs'];model=plan['models'][0]
    rows=[];values={};costs=[];restores=[];latency=[]
    mapping={c['case_id']:c for c in read(ROOT/'alignment/v18/post_analysis_revision1/case_mapping.json')['cases']}
    def collect(selected,spec,out,case,setting,origin):
        row,value=audit_case(selected,spec,out,case);details=mapping[case['case_id']]
        row.update(setting=setting,training_seed=0,source=origin,
            perturbation_suffix=details['perturbation_suffix'],benchmark_difficulty_level=details['benchmark_difficulty_level'],
            optical_family=details['optical_family'],optical_severity=details['optical_severity'])
        assert (setting,case['case_id']) not in values;rows.append(row);values[setting,case['case_id']]=value
    for shard in range(4):
        job=account(jobs[str(shard)]['GPU']);assert job['state'] in ['COMPLETED','TIMEOUT'];costs.append(job)
        out=shard_out(shard);status=read(out/'status.json');restore=read(out/'checkpoint_restore_exact.json')
        assert status['completed_trials']==status['planned_trials']==len(status['results'])==10
        assert status['status']=='completed' or job['state']=='TIMEOUT'
        assert {r['case_id'] for r in status['results']}==set(source['shards'][shard]['case_ids'])
        assert restore['passed'] and restore['tensors']==336 and restore['checkpoint_step']==5000
        assert restore['no_loss_only_head_present'] and restore['no_added_online_teacher_or_projector'];restores.append(dict(shard=shard,**restore))
        profile=status.get('neural_chunk_latency_seconds',{})
        latency.append(dict(shard=shard,GPU_job=job['job_id'],median_native_chunk_seconds=profile.get('median'),measured_chunks=profile.get('count'),
            parent_policy_peak_allocated_bytes=status.get('parent_policy_peak_allocated_bytes'),scope=profile.get('scope','unavailable'),
            online_external_teacher=False,pooled_median='unavailable; raw chunk timings not stored'))
        for case in plan['cases']:
            if case['case_id'] in source['shards'][shard]['case_ids']:
                collect(plan,model,out,case,ORDER[1],'new v20 fixed-C0 target seed0 fixed5000 exposed development')
                parent=model_out()/case['suite'];parent.mkdir(parents=True,exist_ok=True);alias=parent/case['case_id'];actual=(out/case['suite']/case['case_id']).resolve()
                if alias.is_symlink():assert alias.resolve()==actual
                else:assert not alias.exists();alias.symlink_to(actual,target_is_directory=True)
    old=old_plan();assert old['cases']==plan['cases'];control=next(m for m in old['models'] if m['mode']==MODE)
    for case in plan['cases']:collect(old,control,ROOT/'alignment/v16/outputs/native_eval5000_attempt0'/MODE/'seed0',case,ORDER[0],'reused unchanged v16 moving-Memory seed0 fixed5000')
    assert len(rows)==len(values)==80
    pairs=[dict(paired(values[ORDER[0],c['case_id']],values[ORDER[1],c['case_id']],c,ORDER[0]),method=ORDER[1],training_seed=0) for c in plan['cases']]
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    rates=[];differences=[];rng=np.random.default_rng(source['task_bootstrap']['seed']);draws=rng.integers(0,10,(source['task_bootstrap']['repeats'],10))
    for setting in ORDER:
        for group in GROUPS:
            part=[r for r in rows if r['setting']==setting and member(r,group)];assert len(part)==(30 if group=='OOD' else 10)
            successes=sum(r['success'] for r in part);rates.append(dict(setting=setting,group=group,successes=successes,trials=len(part),rate=successes/len(part)))
    for group in GROUPS:
        part=[p for p in pairs if member(p,group)];delta=np.array([sum(int(p['method_success'])-int(p['control_success']) for p in part if p['task_index']==t) for t in range(10)]);den=np.array([sum(p['task_index']==t for p in part) for t in range(10)]);assert np.all(den>0)
        samples=100*delta[draws].sum(1)/den[draws].sum(1)
        differences.append(dict(group=group,cases=len(part),difference_pp=100*delta.sum()/den.sum(),descriptive_task_percentile2p5_pp=float(np.percentile(samples,2.5)),descriptive_task_percentile97p5_pp=float(np.percentile(samples,97.5)),gains=[p['case_id'] for p in part if p['comparison']=='gain'],losses=[p['case_id'] for p in part if p['comparison']=='loss']))
    training=read(BASE/'training_jobs.json')['jobs']
    for key in ['GPU_oldMemory16_fixed16_diagnostic_fit32','GPU_independent_C0_full5000']:
        job=account(training[key]);assert job['state']=='COMPLETED' and job['exit_code']=='0:0';costs.append(job)
    assert len(costs)==len({r['job_id'] for r in costs})==6
    for name,content in [('by_case.csv',rows),('paired_cases.csv',pairs),('success_rates.csv',rates),('paired_differences.csv',differences),('inference_per_shard.csv',latency)]:write_csv(HERE/name,content)
    storage=read(ROOT/'alignment/v6/storage.json');figures=Path(storage['assets_root'])/f'figures/v20_fixed_C0_target/CPU_{os.environ["SLURM_JOB_ID"]}';plot(figures,rates,rows,plan['cases'],plan['category_display_map'])
    result=dict(status='completed40_new_plus40_reused_exposed_development',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=plan['identity_sha256'],evaluation_source_sha256=source['identity_sha256'],new_valid_trials=40,reused_valid_trials=40,training_seed=0,independent_task_init_groups=10,summary=rates,paired_differences=differences,actual336_tensor_restore_per_shard=restores,new_GPU_accounting=costs,successful_retry_cohort_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs),prior_failed_GPU_seconds=326,total_new_v20_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs)+326,discarded_microfit_updates=32,previous_costs='v19 whole11301 and v16 reference19050 GPU seconds reused, not recharged',policy_failures=sum(not r['success'] for r in rows),new_policy_failures=sum(not r['success'] for r in rows if r['setting']==ORDER[1]),valid_infrastructure_errors=0,figures=str(figures),AI_image_review='pending actual inspection',human_reviews=0,online_external_teacher=False,formal_or_reserved=False,goal_achieved=False,metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows},limits='One seed,40 exposed cases/10 task-init groups; three-category LIBERO10/Long subset, not fullLIBEROPlus or unseen-family/state proof. Task bootstrap descriptive, not a calibrated significance claim. Fixed5000, all gains/losses retained.')
    with (HERE/'summary.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    lines=['# v20：固定C0目标的完整开发结果','',result['limits'],'','| Setting | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for setting,label in zip(ORDER,LABELS):
        cells=[]
        for group in GROUPS:
            value=next(r for r in rates if r['setting']==setting and r['group']==group);cells.append(f"{value['successes']}/{value['trials']} ({100*value['rate']:.1f}%)")
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines+=['','40新＋40旧实际配对起点、首输入与RNG/缓存/counter已审计；执行后状态自然分歧，所有520步真实失败保留。四组实际恢复336参数；推理无额外teacher/projector。','',json.dumps(differences,ensure_ascii=False,indent=2),'',f"完整新GPU分配{result['total_new_v20_GPU_seconds']}秒，包括首设备故障326秒和smoke内32次discarded拟合诊断；旧实验不重复计费。原始chunk timings未保存，pooled median unavailable。",'','这是一个独立C0继续训练对照，只有目标来源改变。不是S-VAM完整自生成目标、原AGRA完整复现或新动作头；原视频/动作FM及未来Gaussian接口保留。v3final与140预留未运行。']
    with (HERE/'report.md').open('x') as stream:stream.write('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['metadata_sha256','actual336_tensor_restore_per_shard']},indent=2),flush=True)


if __name__=='__main__':main()
