"""All paired development outcomes, crossed-factor descriptive ranges and resource scope."""
import csv
import datetime
import json
import os
from pathlib import Path
import numpy as np
from .prepare import ROOT,HERE,read,sha,load_plan
from .stats import crossed_rates

def csv_rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def boolean(x):
    assert x in ['True','False'];return x=='True'
def table(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=load_plan();base=ROOT/'alignment/v17';train=read(base/'training_plan.json');primary_path=base/'evaluation/summary.json';primary=read(primary_path)
    assert primary['status']=='completed160_new_plus80_reused_valid_development_rollouts'
    assert primary['training_plan_sha256']==plan['training_plan_sha256'] and primary['new_valid_trials']==160 and primary['reused_valid_trials']==80
    assert primary['all120_within_seed_AB_starts_exact'] and primary['all160_across_seed_case_starts_exact']
    for path,value in primary['metadata_sha256'].items():assert sha(path)==value,path
    starts=read(ROOT/'alignment/v16/monitoring/completed_development/summary.json')
    assert starts['exact_clean_OOD_initial_state_pairs']==60 and starts['clean_OOD_initial_state_comparisons']==60
    rows=csv_rows(base/'evaluation/by_case.csv');assert len(rows)==240
    cases={c['case_id']:c for c in train['evaluation_cases']};modes=train['modes'];seeds=plan['training_seeds'];tasks=sorted({c['task_index'] for c in cases.values()})
    assert seeds==[0,1,2] and len(tasks)==10
    values={}
    for row in rows:
        seed=int(row['training_seed']);case=cases[row['case_id']];mode=row['model']
        assert seed in seeds and mode in modes and int(row['task_index'])==case['task_index'] and row['suite']==case['suite'] and row['category']==case['category']
        key=(seed,mode,row['case_id']);assert key not in values;values[key]=boolean(row['success'])
    assert len(values)==240 and set(values)=={(s,m,c) for s in seeds for m in modes for c in cases}
    raw_pairs=csv_rows(base/'evaluation/paired_cases.csv');assert len(raw_pairs)==120
    for p in raw_pairs:
        s=int(p['training_seed']);c=p['case_id'];assert boolean(p['control_success'])==values[s,modes[0],c] and boolean(p['method_success'])==values[s,modes[1],c]
    def member(case,group):return case['suite']=='plus' if group=='OOD' else case['category']==train['category_display_map'][group]
    rng=np.random.default_rng(plan['bootstrap_seed']);repeats=plan['bootstrap_repeats'];sd=rng.integers(0,3,(repeats,3));td=rng.integers(0,10,(repeats,10))
    differences=[];rate_records=[];resamples={};gaps=[]
    for group in plan['groups']:
        subset=[c for c in cases.values() if member(c,group)];den=np.zeros((3,10));a=np.zeros((3,10));b=np.zeros((3,10))
        for si,s in enumerate(seeds):
            for ti,t in enumerate(tasks):
                chosen=[c for c in subset if c['task_index']==t];den[si,ti]=len(chosen)
                a[si,ti]=sum(values[s,modes[0],c['case_id']] for c in chosen);b[si,ti]=sum(values[s,modes[1],c['case_id']] for c in chosen)
        assert np.all(den>0)
        da=crossed_rates(a,den,sd,td);db=crossed_rates(b,den,sd,td);delta=100*(db-da);resamples[group]=(da,db)
        seed_delta=100*((b-a).sum(axis=1)/den.sum(axis=1))
        differences.append(dict(group=group,control_successes=int(a.sum()),method_successes=int(b.sum()),policy_trials_per_model=int(den.sum()),
            unique_case_specs=len(subset),training_seeds=3,difference_pp=float(100*(b-a).sum()/den.sum()),
            descriptive_crossed_percentile2p5_pp=float(np.percentile(delta,2.5)),descriptive_crossed_percentile97p5_pp=float(np.percentile(delta,97.5)),
            seed0_difference_pp=float(seed_delta[0]),seed1_difference_pp=float(seed_delta[1]),seed2_difference_pp=float(seed_delta[2]),
            positive_seeds=int((seed_delta>0).sum()),negative_seeds=int((seed_delta<0).sum()),zero_seeds=int((seed_delta==0).sum())))
        for si,s in enumerate(seeds):
            for mode,grid in zip(modes,[a,b]):rate_records.append(dict(model=mode,training_seed=s,group=group,successes=int(grid[si].sum()),trials=int(den[si].sum()),rate=float(grid[si].sum()/den[si].sum())))
        for mode,grid in zip(modes,[a,b]):rate_records.append(dict(model=mode,training_seed='pooled',group=group,successes=int(grid.sum()),trials=int(den.sum()),rate=float(grid.sum()/den.sum())))
    reference={(r['model'],str(r['training_seed']),r['group']):r for r in primary['summary']}
    for r in rate_records:
        expected=reference[r['model'],str(r['training_seed']),r['group']]
        assert r['successes']==expected['successes'] and r['trials']==expected['trials'] and r['rate']==expected['rate']
    # Keep the clean/OOD components visible so a lower clean score cannot masquerade as robustness.
    for mi,mode in enumerate(modes):
        C=next(r for r in rate_records if r['model']==mode and r['training_seed']=='pooled' and r['group']=='Clean')
        O=next(r for r in rate_records if r['model']==mode and r['training_seed']=='pooled' and r['group']=='OOD')
        samples=100*(resamples['Clean'][mi]-resamples['OOD'][mi]);gaps.append(dict(model=mode,clean_minus_OOD_pp=100*(C['rate']-O['rate']),descriptive_percentile2p5_pp=float(np.percentile(samples,2.5)),descriptive_percentile97p5_pp=float(np.percentile(samples,97.5))))
    dc=next(r['difference_pp'] for r in differences if r['group']=='Clean');do=next(r['difference_pp'] for r in differences if r['group']=='OOD')
    decomposition=dict(OOD_improvement_component_pp=do,negative_clean_change_component_pp=-dc,total_gap_closure_pp=do-dc,interpretation='A clean decrease narrows the gap but is not an OOD benefit; retain both components')
    case_records=[];hard=[]
    for case in cases.values():
        c=case['case_id'];record=dict(case_id=c,task_index=case['task_index'],category=case['category'])
        for s in seeds:record[f'seed{s}_control']=values[s,modes[0],c];record[f'seed{s}_method']=values[s,modes[1],c]
        record['gains']=sum(values[s,modes[1],c] and not values[s,modes[0],c] for s in seeds);record['losses']=sum(values[s,modes[0],c] and not values[s,modes[1],c] for s in seeds);case_records.append(record)
    for s in seeds:
        for mode in modes:hard.append(dict(model=mode,training_seed=s,successes=sum(values[s,mode,c] for c in plan['old_common_failure_cases']),trials=9,role='old exposed common-failure diagnostic, already within main240'))
    performance=[];inode_bytes={}
    for s in seeds:
        parent=ROOT/'alignment/v16' if s==0 else base
        for mode in modes:
            status=read(parent/'outputs/native_eval5000_attempt0'/mode/f'seed{s}/status.json');assert status['completed_trials']==40
            latency=status['neural_chunk_latency_seconds'];peak=status['parent_policy_peak_allocated_bytes'];assert latency['median']>0 and peak>0
            performance.append(dict(model=mode,training_seed=s,median_neural_chunk_seconds=latency['median'],measured_chunks=latency['count'],parent_Torch_peak_allocated_bytes=peak,online_external_teacher=False))
            out=parent/'outputs/native5000_attempt0'/mode/f'seed{s}'
            for path in out.glob('*.pt'):
                st=path.stat();inode_bytes[(st.st_dev,st.st_ino)]=st.st_size
    extra=read(base/'diagnostics/feature_drift/GPU_accounting_supplement.json');assert extra['state']=='COMPLETED' and extra['allocated_GPU_seconds']==290
    accounting=dict(new_model_cohort_GPU_seconds=primary['allocated_new_GPU_seconds'],extra_existing_checkpoint_diagnostic_GPU_seconds=290,
        total_new_v17_GPU_seconds=primary['allocated_new_GPU_seconds']+290,reused_v16_GPU_seconds=primary['previous_v16_allocated_GPU_seconds'],
        combined_v16_plus_v17_GPU_seconds=primary['allocated_new_GPU_seconds']+290+primary['previous_v16_allocated_GPU_seconds'],
        checkpoint_bytes_all_six_retained_outputs_unique_inodes=sum(inode_bytes.values()),checkpoint_storage_scope='logical bytes of top-level retained/latest delta checkpoint files, including optimizer/RNG; hardlinks deduplicated, excludes common C0, environments/data and prior project versions')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    storage=read(ROOT/'alignment/v6/storage.json');figs=Path(storage['assets_root'])/'figures/v17_completed_development/paired_attempt0';figs.mkdir(parents=True,exist_ok=False)
    groups=plan['groups'];x=np.arange(len(groups));fig,ax=plt.subplots(figsize=(10,4.8))
    for offset,mode,label,color in [(-.18,modes[0],'Augmentation only','#3578b5'),(.18,modes[1],'+ Memory alignment','#e58b2a')]:
        rates=[100*next(r for r in rate_records if r['model']==mode and r['training_seed']=='pooled' and r['group']==g)['rate'] for g in groups]
        bars=ax.bar(x+offset,rates,.36,label=label,color=color)
        for bar,value in zip(bars,rates):ax.text(bar.get_x()+bar.get_width()/2,value+1,f'{value:.1f}%',ha='center',fontsize=10)
    ax.set_xticks(x,['Clean','OOD','Lighting','Background','Sensor']);ax.set_ylim(0,112);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('Success (%)');ax.legend(frameon=False,ncol=2,loc='upper center');ax.spines[['top','right']].set_visible(False)
    fig.text(.5,.01,'Three training seeds; same exposed development cases; not full LIBERO-Plus.',ha='center',fontsize=9);fig.tight_layout(rect=[0,.04,1,1])
    for ext in ['png','pdf']:fig.savefig(figs/f'clean_OOD_success.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    table(HERE/'paired_ranges.csv',differences);table(HERE/'success_rates.csv',rate_records);table(HERE/'case_seed_responses.csv',case_records);table(HERE/'old_common_failure_subset.csv',hard);table(HERE/'inference_performance.csv',performance)
    result=dict(status='completed_predeclared_three_seed_paired_analysis',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),analysis_plan_sha256=plan['identity_sha256'],primary_audit_sha256=sha(primary_path),
        paired_ranges=differences,clean_OOD_gaps=gaps,gap_closure_decomposition=decomposition,resources=accounting,figures=str(figs),policy_trials=240,new_policy_trials=160,reused_policy_trials=80,unique_case_specs=40,unique_task_initialization_groups=10,
        training_seeds=seeds,resampling='20,000 independent seed-row/task-column draws, common across arms/groups; descriptive only, not calibrated small-sample coverage',
        formal_or_reserved=False,new_GPU_jobs=0,new_rollouts_by_analysis=0,human_reviews=0,AI_plot_review='pending actual inspection',goal_achieved=False,
        limits='Exposed development, three seeds, ten task/init groups, known training perturbation families/severities; does not establish unseen-state/family generalization. Same start/RNG rules, later trajectories diverge. No automatic new training or reserved140 execution.')
    target=HERE/'summary.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 三seed配对开发评测：预先固定的统计补充','',result['limits'],'','| Group | Control | Memory | Difference pp | Descriptive2.5–97.5 range pp | Seed0 /1 /2 pp |','|---|---:|---:|---:|---:|---:|']
    for r in differences:lines.append(f'| {r["group"]} | {r["control_successes"]}/{r["policy_trials_per_model"]} | {r["method_successes"]}/{r["policy_trials_per_model"]} | {r["difference_pp"]:+.2f} | [{r["descriptive_crossed_percentile2p5_pp"]:+.2f}, {r["descriptive_crossed_percentile97p5_pp"]:+.2f}] | {r["seed0_difference_pp"]:+.2f} / {r["seed1_difference_pp"]:+.2f} / {r["seed2_difference_pp"]:+.2f} |')
    lines+=['','固定40case规格重复三seed并不构成120个独立物理案例；这组共有10个task/init组。上表是描述性重采样区间，不保证只有3seed时的95%覆盖率，不宣称普遍显著性。全部gain与loss/old9失败子组均保留，无选择性丢弃。',
        '','Clean–OOD差距及分解见summary.json；不能把clean退化导致的差距缩小归为OOD进步。额外290GPU秒已经单列，checkpoint存储去重了hardlink。延迟为驻留策略8动作chunk中位数，排除渲染/IPC/加载，包含首次prompt；峰值只覆盖父策略Torch allocated，非整卡全部进程。',
        '', '重采样借鉴独立抽取行/列的交叉因子思路：[Owen2007, The pigeonhole bootstrap](https://arxiv.org/abs/0712.1111)。该论文不为这里的小样本3seed提供自动覆盖率保证。',
        '',json.dumps(accounting,ensure_ascii=False,indent=2)]
    (HERE/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['paired_ranges']},indent=2))
if __name__=='__main__':main()
