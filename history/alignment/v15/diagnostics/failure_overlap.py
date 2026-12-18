"""Reuse all eligible fixed2000/seed0 developer models; no new policy rollout."""
import argparse
import datetime
import json
import os
from pathlib import Path
from v15.prepare_training import ROOT,BASE,PARENT,sha,digest,read

HERE=Path(__file__).parent
PLAN=HERE/'failure_overlap_plan.json'


def prepare():
    assert not PLAN.exists()
    parent=read(BASE/'training_plan.json');cases=parent['evaluation_cases'];models=[];sources={}
    cohorts=[('v7','alignment/v7/evidence/control2000_plan.json','alignment/v7/outputs/control2000_attempt0'),
             ('v8','alignment/v8/evidence/control2000_plan.json','alignment/v8/outputs/control2000_attempt0'),
             ('v9','alignment/v9/evaluation/evidence/control2000_plan.json','alignment/v9/evaluation/outputs/control2000_attempt0'),
             ('v10','alignment/v10/evaluation/evidence/control2000_plan.json','alignment/v10/evaluation/outputs/control2000_attempt0'),
             ('v11','alignment/v11/evaluation/evidence/control2000_plan.json','alignment/v11/evaluation/outputs/control2000_attempt0'),
             ('v14','alignment/v14/evaluation_overlap/protocol.json','alignment/v14/outputs/native_eval2000_attempt0')]
    for cohort,path,layout in cohorts:
        value=read(ROOT/path);assert digest({k:v for k,v in value.items() if k!='identity_sha256'})==value['identity_sha256']
        assert value['cases']==cases,('Different configured cases',cohort)
        sources[path]=sha(ROOT/path)
        for model in value['models']:
            mode=model['mode'];assert model.get('step',2000)==2000 and model.get('training_seed',0)==0
            out=ROOT/layout/mode/'seed0';state=read(out/'status.json')
            assert state['status']=='completed' and state['completed_trials']==40
            # Bind the original resolved model and source contract from its actual
            # recorded status. The per-case audit checks this identity separately.
            contract=state['contract'];assert contract['plan']==value['identity_sha256']
            assert contract['sources']==value['sources']
            actual=contract['model'];assert actual['mode']==mode and actual['step']==2000
            assert sha(actual['checkpoint'])==actual['sha256']
            models.append(dict(label=cohort+'/'+mode,cohort=cohort,mode=mode,output=str(out),
                original_protocol=path,model=actual,status_sha256=sha(out/'status.json')))
    assert len(models)==12
    for path in [Path(__file__),HERE/'failure_overlap.sbatch']:
        sources[str(path.relative_to(ROOT))]=sha(path)
    value=dict(status='frozen_existing_result_diagnostic_selection_before_joint_case_analysis',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=models,cases=cases,
        cases_sha256=digest(cases),selection='All completed fixed2000 seed0 models in v7,v8,v9,v10,v11,v14; no outcome selection',
        excluded='v3/v4 different protocol; v8 later4000 endpoints and v12/v13 different1000 budget; current v15 unfinished',
        scope='Adaptive diagnostic of exposed developer40; distinct data domains/teachers/augmentations, no cross-cohort causal estimate',
        paired_scope='Require actual first physical state and both-camera/proprio/instruction hashes to agree before joint per-case comparisons',
        new_GPU_jobs=0,new_policy_rollouts=0,sources=sources)
    value['identity_sha256']=digest(value);PLAN.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(status=value['status'],models=len(models),case_records=480,identity_sha256=value['identity_sha256']),indent=2))


def analyze():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=read(PLAN);assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for path,expected in plan['sources'].items():assert sha(ROOT/path)==expected,path
    out=HERE/'failure_overlap_completed';assert not out.exists();out.mkdir()
    import numpy as np
    from v13.orchestration.audit import audit_case,write_csv
    observed={};rows=[];metadata_hashes={};status_hashes={}
    for descriptor in plan['models']:
        source=read(ROOT/descriptor['original_protocol']);source=dict(source,models=[descriptor['model']])
        folder=Path(descriptor['output']);assert sha(folder/'status.json')==descriptor['status_sha256']
        status_hashes[str(folder/'status.json')]=descriptor['status_sha256']
        for case in plan['cases']:
            row,value=audit_case(source,descriptor['model'],folder,case)
            row.update(model=descriptor['label'],cohort=descriptor['cohort'],source='reused actual completed developer rollout; not new')
            rows.append(row);observed[descriptor['label'],case['case_id']]=value
            metadata_hashes[row['metadata']]=sha(row['metadata'])
    labels=[m['label'] for m in plan['models']];paired=[];excluded=[];rates=[]
    for case in plan['cases']:
        key=case['case_id'];reference=observed[labels[0],key]
        state_equal=all(np.array_equal(reference['state'],observed[label,key]['state']) for label in labels)
        inputs_equal=all(reference['inputs']==observed[label,key]['inputs'] for label in labels)
        row=dict(case_id=key,task_index=case['task_index'],category=case['category'],suite=case['suite'],
            base_task_name=case['spec']['base_task_name'],Plus_id=case['spec'].get('id'),Plus_name=case['spec'].get('name'),
            initial_physics_exact=state_equal,initial_inputs_exact=inputs_equal,
            **{label:observed[label,key]['success'] for label in labels})
        if state_equal and inputs_equal:
            row.update(successful_models=sum(observed[label,key]['success'] for label in labels),model_count=len(labels))
            paired.append(row)
        else:excluded.append(row)
    groups=['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==group
    for label in labels:
        for group in groups:
            selected=[r for r in rows if r['model']==label and member(r,group)]
            successes=sum(r['success'] for r in selected)
            rates.append(dict(model=label,group=group,successes=successes,trials=len(selected),rate=successes/len(selected)))
    overlap=[]
    for group in groups:
        selected=[r for r in paired if member(r,group)]
        overlap.append(dict(group=group,paired_cases=len(selected),all12_failure=[r['case_id'] for r in selected if r['successful_models']==0],
            all12_success=[r['case_id'] for r in selected if r['successful_models']==12],
            mixed=[r['case_id'] for r in selected if 0<r['successful_models']<12]))
    write_csv(out/'all_reused_by_case.csv',rows);write_csv(out/'success_rates.csv',rates)
    if paired:write_csv(out/'paired_success_matrix.csv',paired)
    if excluded:write_csv(out/'initial_input_or_physics_mismatch.csv',excluded)
    figures=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v15_prior_failure_overlap/fixed_attempt0'
    assert not figures.exists();figures.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    display_order={'Clean':0,'Light Conditions':1,'Background Textures':2,'Sensor Noise':3}
    selected=sorted(paired,key=lambda r:(display_order[r['category']],r['task_index']))
    if selected:
        values=np.asarray([[int(row[label]) for label in labels] for row in selected])
        fig,axis=plt.subplots(figsize=(12,12));axis.imshow(values,aspect='auto',vmin=0,vmax=1,cmap=matplotlib.colors.ListedColormap(['#efb9aa','#6faaa2']))
        short={'Clean':'Clean','Light Conditions':'Light','Background Textures':'Background','Sensor Noise':'Sensor'}
        axis.set_yticks(range(len(selected)),[f'{short[row["category"]]} T{row["task_index"]} ({row["case_id"]})' for row in selected],fontsize=8)
        names=[label.replace('native_','').replace('warm_','').replace('_',' ') for label in labels]
        axis.set_xticks(range(len(labels)),names,rotation=55,ha='right',fontsize=9)
        for i in range(1,len(selected)):
            if selected[i]['category']!=selected[i-1]['category']:axis.axhline(i-.5,color='white',linewidth=2)
        axis.set_title('Existing developer cases: success (green), failure (red)\n12 completed seed0 / 2,000-update policies; no new rollouts',fontsize=12)
        fig.text(.5,.012,'Same verified starts and initial inputs; trajectories diverge. Cross-cohort training differences prevent causal attribution.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.025,1,1])
        for suffix in ['png','pdf']:fig.savefig(figures/f'case_success_matrix.{suffix}',dpi=180)
        plt.close(fig)
    result=dict(status='completed_CPU_existing480_record_failure_overlap',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=plan['identity_sha256'],audited_model_case_records=len(rows),
        distinct_initial_case_specs=40,models=len(labels),fully_paired_cases=len(paired),excluded_joint_cases=len(excluded),
        success_rates=rates,overlap=overlap,figures_directory=str(figures),metadata_sha256=metadata_hashes,status_sha256=status_hashes,
        human_reviews=0,new_GPU_jobs=0,new_rollouts=0,current_v15_results=None,scope=plan['scope'],
        caveat='Common failure is not proof of impossibility. At least one prior success is not a deployable selector or ensemble result.')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 既有开发失败重叠：复用结果分析','',f'核验12个模型的480个旧model-case记录，40个不同案例；其中{len(paired)}个案例在12模型间的真实物理起点和初始图像/proprio/instruction完全一致，{len(excluded)}个不一致案例被排除出联合重叠分析。没有新增GPU或rollout。',
        '', '纳入规则在联合分析前固定：v7/v8/v9/v10/v11/v14全部已完成seed0、2000步模型。不同数据域、增强和教师之间不能用这个表作单因素因果比较。v15还未完成，不纳入旧结果标签。',
        '', '| 类别 | 已验证配对案例 | 12模型均失败 | 12模型均成功 | 标签有分歧 |','|---|---:|---|---|---|']
    for group in overlap:lines.append('| '+group['group']+' | '+str(group['paired_cases'])+' | '+', '.join(group['all12_failure'])+' | '+', '.join(group['all12_success'])+' | '+', '.join(group['mixed'])+' |')
    lines+=['', '共同失败不证明任务或扰动不可能完成；其他模型曾成功也不等于已经训练出一个能自动选对策略的模型。这是已经暴露的单seed开发诊断，不是新正式测试或完整LIBERO-Plus，也没有新增人类录像审阅。',
        '',f'图表目录：{figures}。paired_success_matrix.csv给出每个模型的原始逐案例标签，all_reused_by_case.csv保留原始metadata和视频来源。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['metadata_sha256','status_sha256','success_rates']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    prepare() if args.prepare else analyze()
