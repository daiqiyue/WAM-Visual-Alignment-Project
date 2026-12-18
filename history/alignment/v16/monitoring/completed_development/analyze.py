"""All80 results, fixed diagnostic subgroup and all60 clean/OOD start comparisons."""
import csv
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v16.prepare_training import ROOT,BASE,MODES,sha,read

HERE=Path(__file__).resolve().parent

def table(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    frozen=read(HERE/'plan.json');plan=read(BASE/'training_plan.json')
    for path,expected in frozen['sources'].items():assert sha(ROOT/path)==expected,path
    proof=read(BASE/'evaluation/summary.json')
    assert proof['training_plan_sha256']==plan['identity_sha256']==frozen['training_plan_sha256']
    assert proof['new_valid_trials']==80 and proof['unique_initial_cases']==40
    for path,expected in proof['metadata_sha256'].items():assert sha(path)==expected,path
    with (BASE/'evaluation/by_case.csv').open() as stream:cases=list(csv.DictReader(stream))
    assert len(cases)==80 and len({(r['model'],r['case_id']) for r in cases})==80
    for row in cases:assert row['success'] in ['True','False']
    successes={(r['model'],r['case_id']):r['success']=='True' for r in cases}
    subgroup=frozen['prior_common_failure_case_ids'];assert len(subgroup)==9
    subset=[]
    for mode in MODES:
        selected=[c for c in plan['evaluation_cases'] if c['case_id'] in subgroup];assert len(selected)==9
        subset.append(dict(model=mode,successes=sum(successes[mode,c['case_id']] for c in selected),trials=9,
            successful_cases=[c['case_id'] for c in selected if successes[mode,c['case_id']]],
            scope='Fixed prior12-model common-failure subset, not a new benchmark or an alignment-only causal comparison with old2000 models'))
    start_rows=[]
    clean={c['task_index']:c for c in plan['evaluation_cases'] if c['suite']=='clean'}
    for mode in MODES:
        out=BASE/'outputs/native_eval5000_attempt0'/mode/'seed0'
        for case in plan['evaluation_cases']:
            if case['suite']!='plus':continue
            reference=clean[case['task_index']];assert reference['spec']['base_task_name']==case['spec']['base_task_name']
            a_path=out/'clean'/reference['case_id'];b_path=out/'plus'/case['case_id']
            a=np.load(a_path/'initial_sim_state.npy');b=np.load(b_path/'initial_sim_state.npy')
            assert np.isfinite(a).all() and np.isfinite(b).all()
            shape_equal=a.shape==b.shape;exact=shape_equal and np.array_equal(a,b)
            maximum=float(np.max(np.abs(a-b))) if shape_equal else None
            ai=read(a_path/'first_input.json');bi=read(b_path/'first_input.json')
            start_rows.append(dict(model=mode,task_index=case['task_index'],clean_case=reference['case_id'],OOD_case=case['case_id'],
                category=case['category'],base_task_name=case['spec']['base_task_name'],state_shape_equal=shape_equal,
                initial_physics_exact=exact,max_abs_state_difference=maximum,
                within_diagnostic1e12=maximum is not None and maximum<=1e-12,
                initial_proprio_hash_equal=ai['proprio_sha256']==bi['proprio_sha256'],
                initial_external_hash_changed=ai['image_sha256']!=bi['image_sha256'],
                initial_wrist_hash_changed=ai['wrist_sha256']!=bi['wrist_sha256'],instruction_equal=ai['instruction']==bi['instruction']))
    assert len(start_rows)==60
    table(HERE/'clean_OOD_initial_pairing.csv',start_rows);table(HERE/'prior_common_failure_subset.csv',subset)
    groups=['Clean','OOD','Light','Background','Sensor'];rates=proof['summary']
    assert len(rates)==10 and {(r['model'],r['group']) for r in rates}=={(mode,g) for mode in MODES for g in groups}
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assets=Path(read(ROOT/'alignment/v6/storage.json')['assets_root']);figures=assets/'figures/v16_completed_development/fixed_attempt0'
    figures.mkdir(parents=True,exist_ok=False)
    fig,ax=plt.subplots(figsize=(8.8,4.5));x=np.arange(5);width=.35
    labels=['Augmentation only','+ Memory alignment']
    for mode,offset,color,label in zip(MODES,[-width/2,width/2],['#3578b5','#e58b2a'],labels):
        values=[100*next(r['rate'] for r in rates if r['model']==mode and r['group']==g) for g in groups]
        bars=ax.bar(x+offset,values,width=width,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1f}%' for v in values],padding=3,fontsize=9)
    ax.set_xticks(x,['Clean','OOD','Lighting','Background','Sensor noise']);ax.set_ylim(0,109);ax.set_yticks(range(0,101,20));ax.set_ylabel('Success (%)')
    ax.set_title('Development success: seed 0, 5,000 updates',pad=36,fontsize=12)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.text(.5,.01,'Exposed development subset; not full LIBERO-Plus',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.035,1,1])
    for ext in ['png','pdf']:fig.savefig(figures/f'clean_OOD_success.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    result=dict(status='completed_CPU_all80_presentation_and_start_pairing',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=plan['identity_sha256'],
        main_report_sha256=sha(BASE/'evaluation/summary.json'),valid_trials=80,summary=rates,paired_differences=proof['paired_differences'],
        prior_common_failure_subset=subset,clean_OOD_initial_state_comparisons=60,
        exact_clean_OOD_initial_state_pairs=sum(r['initial_physics_exact'] for r in start_rows),
        within_diagnostic1e12_pairs=sum(r['within_diagnostic1e12'] for r in start_rows),
        initial_proprio_hash_equal_pairs=sum(r['initial_proprio_hash_equal'] for r in start_rows),
        frozen_within_case_AB_gate='Unchanged exact physics/input gate already passed by primary report;1e-12 is descriptive here only',
        figures=str(figures),human_reviews=0,new_GPU_jobs=0,new_policy_rollouts=0,goal_achieved=False,
        interpretation='One seed/exposed cases; task bootstrap is descriptive, not training-seed or unseen-family evidence. Shared initial state does not prove identical dynamics or later trajectories.')
    target=HERE/'summary.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v16：80开发结果展示与完整起点核对','',result['interpretation'],'',
        '| 模型 | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        cells=[]
        for group in groups:
            r=next(r for r in rates if r['model']==mode and r['group']==group);cells.append(f'{r["successes"]}/{r["trials"]} ({100*r["rate"]:.1f}%)')
        lines.append('| '+mode+' | '+' | '.join(cells)+' |')
    lines+=['','图中只显示真实百分比，原始分子分母在表格/CSV保留；不扩大C0分母或把重复扰动当独立示范。',
        '',f'两模型所有clean/OOD同task起点比较60组：精确相同{result["exact_clean_OOD_initial_state_pairs"]}/60，描述性1e-12内{result["within_diagnostic1e12_pairs"]}/60；这不修改主对照按case的精确配对门槛，也不证明后续轨迹同态。',
        '','如某些跨suite起点不一致，clean/OOD差距不能仅归因为视觉。即使起点一致，也不能单靠state数组证明全部动力学配置相同。原始比较逐条保留，不丢弃不利或不匹配案例。',
        '','原先12个设置共同失败的9例是预先固定诊断子组，不能把它当全量benchmark或与旧2000模型做单一loss因果解释：',json.dumps(subset,ensure_ascii=False,indent=2),
        '','主要收益与损失、描述性task bootstrap见原evaluation/report.md与paired_cases.csv。单seed、旧暴露案例、已知光学家族的结果不足以证明跨seed/未见家族的普遍收益；不从正式保留成绩反复调参。',
        '',f'Figure: {figures}/clean_OOD_success.png']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['summary','paired_differences']},indent=2),flush=True)

if __name__=='__main__':main()
