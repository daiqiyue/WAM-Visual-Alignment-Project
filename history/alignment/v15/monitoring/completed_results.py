"""Display all four actual development policies and the pre-fixed old-failure subgroup."""
import datetime
import json
import os
from pathlib import Path
from v15.prepare_training import ROOT,BASE,PARENT,sha,digest,read

HERE=Path(__file__).parent


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    config=read(HERE/'completed_results_plan.json')
    assert digest({k:v for k,v in config.items() if k!='identity_sha256'})==config['identity_sha256']
    for name,expected in config['sources'].items():assert sha(ROOT/name)==expected,name
    result=read(BASE/'evaluation/summary.json')
    assert result['status']=='completed_new40_and_reused120_valid_development_rollouts'
    assert result['training_plan_sha256']==config['training_plan_sha256']
    assert result['new_valid_trials']==40 and result['reused_valid_trials']==120
    assert result['unique_initial_cases']==40 and result['unique_model_case_records']==160
    for path,expected in result['metadata_sha256'].items():assert sha(path)==expected
    group=read(BASE/'diagnostics/prior_common_failure_subgroup.json')
    assert digest({k:v for k,v in group.items() if k!='identity_sha256'})==group['identity_sha256']
    assert result['cases_sha256']==group['full_case_hash']
    assert sha(BASE/'diagnostics/failure_overlap_completed/summary.json')==group['source_summary_sha256']
    import csv
    with (BASE/'evaluation/by_case.csv').open() as stream:rows=list(csv.DictReader(stream))
    with (BASE/'evaluation/paired_cases.csv').open() as stream:pairs=list(csv.DictReader(stream))
    def success(row):
        assert row['success'] in ['True','False']
        return row['success']=='True'
    modes=['native_photometric','native_photometric_readout','native_background_aug','native_background_readout']
    names=['Photometric','Photometric\n+ Readout','Background','Background\n+ Readout']
    assert len(rows)==160 and all(sum(row['model']==mode for row in rows)==40 for mode in modes)
    newmode=modes[1];subset=group['prior_common_failure_cases'];assert len(subset)==9
    newrows=[row for row in rows if row['model']==newmode and row['case_id'] in subset]
    assert len(newrows)==9
    subgroup=dict(cases=9,successes=sum(success(row) for row in newrows),
        solved=[row['case_id'] for row in newrows if success(row)],not_solved=[row['case_id'] for row in newrows if not success(row)],
        prior_successes=0,prior_models=12,selection='Fixed from prior12 observed policies before any v15 rollout outcome',
        scope='Exposed diagnostic subgroup only, original30 OOD denominator unchanged')
    delta=next(d for d in result['paired_differences'] if d['control']==modes[0] and d['method']==newmode and d['group']=='OOD')
    training=read(BASE/'full_native_photometric_readout_admission.json');assert training['passed']
    eval_status=read(BASE/'outputs/native_eval2000_attempt0'/newmode/'seed0/status.json')
    out=HERE/'completed_development40';assert not out.exists();out.mkdir()
    storage=read(ROOT/'alignment/v6/storage.json');figures=Path(storage['assets_root'])/'figures/v15_completed_development/fixed_attempt0'
    assert not figures.exists();figures.mkdir(parents=True)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def rate(mode,group):return next(row for row in result['summary'] if row['model']==mode and row['group']==group)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    x=np.arange(4);fig,axis=plt.subplots(figsize=(8,4.5));width=.34
    for label,offset,color in [('Clean',-width/2,'#7a7a7a'),('OOD',width/2,'#2474b5')]:
        bars=axis.bar(x+offset,[100*rate(mode,label)['rate'] for mode in modes],width,label=label,color=color)
        axis.bar_label(bars,labels=[f'{100*rate(mode,label)["rate"]:.1f}%' for mode in modes],padding=3,fontsize=10)
    axis.set_xticks(x,names);axis.set_ylim(0,112);axis.set_yticks([0,25,50,75,100]);axis.set_ylabel('Success rate (%)');axis.grid(axis='y',alpha=.16);axis.set_axisbelow(True)
    axis.legend(loc='upper right',frameon=False,ncol=2);axis.set_title('Fixed development cases: seed0, 2,000 updates',pad=13)
    fig.text(.5,.015,'10 clean + 30 exposed OOD cases per policy; three visual categories, not full LIBERO-Plus.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1])
    for suffix in ['png','pdf']:fig.savefig(figures/f'clean_OOD_success.{suffix}',dpi=180)
    plt.close(fig)
    latency=eval_status.get('neural_chunk_latency_seconds',{});peak=eval_status.get('parent_policy_peak_allocated_bytes')
    proof=dict(status='completed_actual_four_cell_figures_and_prior_failure_subgroup',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),analysis_plan_sha256=config['identity_sha256'],
        source_result_sha256=sha(BASE/'evaluation/summary.json'),actual_new_rollouts=40,reused_rollouts=120,
        unique_initial_cases=40,summary=result['summary'],primary_OOD_comparison=delta,prior_common_failure_subgroup=subgroup,
        new_GPU_seconds=result['allocated_new_GPU_seconds'],resident_chunk_latency_seconds=latency,
        parent_policy_peak_allocated_GiB=peak/1024**3 if peak is not None else None,
        figures_directory=str(figures),new_GPU_jobs=0,additional_rollouts=0,formal_or_reserved=False,human_reviews=0,
        goal_achieved=False,goal_note='A single-seed exposed subset cannot establish the requested general near-clean OOD performance')
    (out/'summary.json').write_text(json.dumps(proof,indent=2)+'\n')
    lines=['# v15完整开发结果：四组对照','', '新增40条已全部终审，旧120条只读复用；160个model-case记录、40个不同起点。全部模型独立C0、seed0、固定2000终点。发布C0见过libero_all，后训练仅LIBERO-10。','',
        '| 设置 | Clean | OOD | 光照 | 背景 | 传感器 |','|---|---:|---:|---:|---:|---:|']
    for mode in modes:
        cells=[]
        for label in ['Clean','OOD','Light','Background','Sensor']:
            item=rate(mode,label);cells.append(f'{item["successes"]}/{item["trials"]} ({100*item["rate"]:.1f}%)')
        lines.append('| '+mode+' | '+' | '.join(cells)+' |')
    lines+=['',f'主要对比是新增光度读取对齐减匹配光度基线，OOD差{delta["difference_pp"]:+.2f}个百分点；该固定开发子集的任务bootstrap描述区间为{delta["descriptive_task_percentile95_pp"]}个百分点。',
        '',f'配对收益案例：{delta["gains"]}；配对损失案例：{delta["losses"]}。真实520步失败均保留，不为改善结果重跑。',
        '',f'预先固定的9个历史共同失败中，新模型成功{subgroup["successes"]}/9：{subgroup["solved"]}；其余仍失败：{subgroup["not_solved"]}。此子组不替代原30个OOD分母。',
        '', '上述区间只描述这批已暴露案例和一个训练seed，不覆盖训练seed、方法筛选或未见扰动的不确定性。更小的clean−OOD差也可能来自clean下降；必须与完整成功数、配对增损一起解释。loss、读取相似度或动作变化不能代替控制收益。',
        '', '这轮不是完整LIBERO-Plus或新正式测试。尚不能据此把整个近clean OOD目标标成完成；下一步选择应依据完整结果和既有机制证据，不追求获得正结果。',
        '',f'图表：{figures}/clean_OOD_success.png（图中仅百分比；原始分子分母在本表和CSV保留）。原始逐案例、视频路径与配对关系在evaluation/by_case.csv和paired_cases.csv。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in proof.items() if k!='summary'},indent=2),flush=True)


if __name__=='__main__':main()
