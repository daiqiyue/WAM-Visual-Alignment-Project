"""CPU-only, all completed native5000 seed0 cohorts; no new policy execution."""
import csv
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v21.common import ROOT,read,sha,digest,checked
from v21.training_common import completed

HERE=Path(__file__).resolve().parent
SPECS=[
 ('v16_aug','v16 Aug','alignment/v21/evaluation','setting','old_aug','original photometric+optical','none'),
 ('v16_memory','v16 Memory','alignment/v21/evaluation','setting','old_memory','original photometric+optical','moving Memory'),
 ('v18_theia','v18 Theia','alignment/v18/evaluation_sharded','model','native_theia_current','original photometric+optical','Theia current'),
 ('v18_memory_theia','v18 Mem+Theia','alignment/v18/evaluation_sharded','model','native_memory_theia_current','original photometric+optical','Memory+Theia'),
 ('v19_low_theia','v19 Low Theia','alignment/v19/evaluation','setting','v19_memory_theia_tenth','original photometric+optical','Memory+Theia tenth lambda'),
 ('v20_fixed_C0','v20 Fixed C0','alignment/v20/retry1/evaluation','setting','fixed_C0_Memory','original photometric+optical','fixed C0 Memory'),
 ('v21_aug','v21 BG Aug','alignment/v21/evaluation','setting','new_aug','procedural background+optical','none'),
 ('v21_memory','v21 BG Memory','alignment/v21/evaluation','setting','new_memory','procedural background+optical','moving Memory'),
 ('v22_global','v22 Weighted','alignment/v22/evaluation','setting','weighted_memory','procedural background+optical','global action-gradient weighted Memory'),
]

def write_csv(path,rows):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=checked(HERE/'plan.json');assert plan['cohorts']==[list(s) for s in SPECS]
    rows=[];by_case={};reference={};completed_jobs={}
    v21=list(csv.DictReader((ROOT/'alignment/v21/evaluation/by_case.csv').open()))
    for row in v21:
        if row['setting']=='new_aug':
            p=Path(row['metadata']).parent
            reference[row['case_id']]=(read(p/'first_input.json'),np.load(p/'initial_sim_state.npy',allow_pickle=False),read(p/'reset.json'))
    assert len(reference)==40
    cohorts=[]
    for key,label,relative,field,selection,data,auxiliary in SPECS:
        directory=ROOT/relative;summary=read(directory/'summary.json');completed_jobs[summary['CPU_job']]=completed(summary['CPU_job'])
        raw=[r for r in csv.DictReader((directory/'by_case.csv').open()) if r[field]==selection]
        assert len(raw)==40 and {r['case_id'] for r in raw}==set(reference)
        assert len({r['checkpoint_sha256'] for r in raw})==1
        for row in raw:
            p=Path(row['metadata']);metadata=read(p)
            assert sha(p)==summary['metadata_sha256'][str(p)]
            assert metadata['matched_training_updates']==5000 and metadata['formal_or_reserved'] is False
            assert metadata['status']=='completed' and metadata['success']==(row['success']=='True')
            assert metadata['steps']==int(row['steps']) and metadata['checkpoint_sha256']==row['checkpoint_sha256']
            assert row['training_seed']=='0' and row['reset_cache_RNG_actions_verified']=='True'
            initial,state,reset=reference[row['case_id']]
            first=read(p.parent/'first_input.json');physical=np.load(p.parent/'initial_sim_state.npy',allow_pickle=False)
            actual_reset=read(p.parent/'reset.json')
            # Input/physics comparability is measured, never assumed from same ID.
            value=dict(cohort=key,label=label,case_id=row['case_id'],task_index=int(row['task_index']),suite=row['suite'],
                category=row['category'],base_task_name=row['base_task_name'],Plus_id=row['Plus_id'],Plus_name=row['Plus_name'],
                perturbation_suffix=row['perturbation_suffix'],optical_family=row['optical_family'],optical_severity=row['optical_severity'],
                success=metadata['success'],steps=metadata['steps'],termination_reason=metadata['termination_reason'],
                checkpoint_sha256=metadata['checkpoint_sha256'],metadata=str(p),metadata_sha256=sha(p),
                input_exact_v21=first==initial,physics_exact_v21=np.array_equal(physical,state),
                reset_record_exact_v21=actual_reset==reset,
                training_augmentation=data,alignment=auxiliary,source_csv=str(directory/'by_case.csv'))
            rows.append(value);by_case[key,row['case_id']]=value
        cohorts.append(dict(cohort=key,label=label,augmentation=data,alignment=auxiliary,checkpoint_sha256=raw[0]['checkpoint_sha256']))
    assert len(rows)==len(by_case)==360
    compatible=all(r['input_exact_v21'] and r['physics_exact_v21'] for r in rows)
    ids=sorted(reference)
    cases=[]
    for case in ids:
        sample=by_case['v21_aug',case];part=[by_case[s[0],case] for s in SPECS]
        cases.append(dict(case_id=case,task_index=sample['task_index'],category=sample['category'],base_task_name=sample['base_task_name'],
            Plus_name=sample['Plus_name'],optical_family=sample['optical_family'],optical_severity=sample['optical_severity'],
            successes_across_nine_cohorts=sum(r['success'] for r in part),cohorts=9,
            failed_cohorts=';'.join(r['cohort'] for r in part if not r['success']),
            successful_cohorts=';'.join(r['cohort'] for r in part if r['success']),
            all_inputs_physics_exact=all(r['input_exact_v21'] and r['physics_exact_v21'] for r in part)))
    rates=[];tasks=[]
    for spec in SPECS:
        key,label=spec[:2]
        for category in ['Clean','OOD','Light Conditions','Background Textures','Sensor Noise']:
            part=[r for r in rows if r['cohort']==key and (r['suite']=='plus' if category=='OOD' else r['category']==category)]
            assert len(part)==(30 if category=='OOD' else 10)
            rates.append(dict(cohort=key,label=label,category=category,successes=sum(r['success'] for r in part),trials=len(part)))
        for task in range(10):
            part=[r for r in rows if r['cohort']==key and r['task_index']==task]
            tasks.append(dict(cohort=key,task_index=task,clean_successes=sum(r['success'] for r in part if r['suite']=='clean'),
                clean_trials=1,OOD_successes=sum(r['success'] for r in part if r['suite']=='plus'),OOD_trials=3))
    for name,data in [('all360_records.csv',rows),('all40_case_intersections.csv',cases),('cohort_success_counts.csv',rates),('task_counts.csv',tasks)]:write_csv(HERE/name,data)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    destination=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v23_time_balanced_weighting'/f'history_matrix_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(parents=True,exist_ok=False)
    ordered=[]
    for task in range(10):
        ordered += [f'clean_case{task:03d}']+[f'plus_case{task*3+j:03d}' for j in range(3)]
    matrix=np.array([[by_case[s[0],case]['success'] for s in SPECS] for case in ordered],dtype=np.int8)
    fig,ax=plt.subplots(figsize=(13,13),layout='constrained');ax.imshow(matrix,aspect='auto',cmap=ListedColormap(['#c77979','#5b9878']),vmin=0,vmax=1)
    ax.set_xticks(range(9),[s[1] for s in SPECS],rotation=35,ha='left',fontsize=8);ax.xaxis.tick_top()
    labels=[]
    for case in ordered:
        r=by_case['v21_aug',case];kind={'Clean':'Clean','Light Conditions':'Light','Background Textures':'Background','Sensor Noise':'Sensor'}[r['category']]
        labels.append(f'T{r["task_index"]} {kind}: {case}')
    ax.set_yticks(range(40),labels,fontsize=8)
    for y in range(40):
        for x in range(9):ax.text(x,y,'S' if matrix[y,x] else 'F',ha='center',va='center',color='white',fontsize=8)
    for y in range(4,40,4):ax.axhline(y-.5,color='white',lw=2)
    ax.set_title('All completed native-expert seed0 / 5,000-update development cohorts',pad=77,fontsize=12)
    fig.supxlabel('Existing exposed40 only; no new rollout or independent replication.\nAugmentation and teacher/module differences are explicit; this is not a single-loss causal ranking.',fontsize=10)
    for suffix in ['png','pdf']:fig.savefig(destination/f'all_cohort_cases.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    common=[r['case_id'] for r in cases if r['category']!='Clean' and r['successes_across_nine_cohorts']==0]
    never_failed=[r['case_id'] for r in cases if r['category']!='Clean' and r['successes_across_nine_cohorts']==9]
    result=dict(status='completed_CPU_readonly_historical_case_intersections',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=plan['identity_sha256'],
        unique_cohorts=9,unique_cases=40,records=360,all_actual_first_inputs_and_physics_exact=compatible,
        common_OOD_failures_all9=common if compatible else None,OOD_success_all9=never_failed if compatible else None,
        mismatching_records=[{k:r[k] for k in ['cohort','case_id','input_exact_v21','physics_exact_v21']} for r in rows if not(r['input_exact_v21'] and r['physics_exact_v21'])],
        reset_record_exact_count=sum(r['reset_record_exact_v21'] for r in rows),
        figures=str(destination),cohorts=cohorts,prior_summary_CPU_jobs=completed_jobs,new_GPU_jobs=0,new_rollouts=0,
        AI_image_review='pending actual inspection',human_reviews=0,full_video_playback=0,formal_or_reserved=False,goal_achieved=False,
        limits='Nine adaptively developed seed0 models are neither independent seeds nor a prespecified method leaderboard. Intersection is a historical diagnostic, not an achievable oracle policy, proof of impossibility, or future-test result. Different augmentation/teachers/modules prevent single-loss causal ranking. Prior strict action/RNG audits reused; this CPU step checks source hashes, metadata and canonical starts, not new policy execution.')
    with (HERE/'summary.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    lines=['# 九个已完成5,000步模型的共同失败：只读CPU诊断','',result['limits'],'',
        f'实际360条原记录／40案例；起点RGB、proprio、指令和物理状态全部匹配v21 canonical：{compatible}。',
        '没有新增训练或rollout；旧严格报告的动作／RNG审计只读复用。','',
        '| Setting | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for s in SPECS:
        cells=[next(r for r in rates if r['cohort']==s[0] and r['category']==c) for c in ['Clean','OOD','Light Conditions','Background Textures','Sensor Noise']]
        lines.append('| '+s[1]+' | '+' | '.join(f'{r["successes"]}/{r["trials"]}' for r in cells)+' |')
    lines+=['',f'全部9模型共同OOD失败：{result["common_OOD_failures_all9"]}。',f'全部9模型共同OOD成功：{result["OOD_success_all9"]}。',
        '共同失败只能说明这9个已有模型尚未解决，不能称任务不可解。跨方法不同训练增强、辅助教师／模块和多轮开发差异必须保留，不能把最高分当成经新测试确认的泛化成绩。',
        'v23新的时间均衡模型仍在训练，未进入此表；以后不得改写这次固定9模型快照。',f'图表：{destination}。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['cohorts']},indent=2))

if __name__=='__main__':main()
