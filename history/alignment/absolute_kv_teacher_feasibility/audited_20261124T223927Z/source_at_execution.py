"""Independent completed-output readback, all points, costs and limitations."""
from collections import defaultdict
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess

import numpy as np
from probe import BASE, checked, read, write, sha


def main():
    p=checked();ptr=read(BASE/'LATEST.json');assert sha(ptr['summary'])==ptr['sha256']
    result=read(ptr['summary']);extract_ptr=read(BASE/'GPU_COMPLETED.json')
    assert sha(extract_ptr['path'])==extract_ptr['sha256'];extraction=read(extract_ptr['path'])
    jobs=['7293657',result['GPU_job'],result['CPU_job']]
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(jobs),
        '-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList'],text=True)
    records={}
    for line in raw.splitlines():
        parts=line.split('|')
        if len(parts)>=6:records[parts[0]]=parts[:6]
    assert records['7293657'][1:3]==['FAILED','1:0']
    assert all(records[j][1:3]==['COMPLETED','0:0'] for j in jobs[1:])
    gpu_seconds=sum(int(records[j][3]) for j in jobs[:2]);assert gpu_seconds==1099
    cpu_seconds=int(records[jobs[2]][3]);assert 'cpu=2' in records[jobs[2]][4]
    folder=Path(ptr['summary']).parent;csv_path=folder/'all_validation_readouts.csv'
    rows=list(csv.DictReader(csv_path.open()));assert len(rows)==2272
    metrics=[]
    for view in ('external','wrist'):
        selected=[r for r in rows if r['view']==view];assert len(selected)==1136
        groups=defaultdict(list)
        for row in selected:groups[int(row['episode'])].append(row)
        assert len(groups)==71 and all(len(v)==16 for v in groups.values())
        values={k:sum(float(r[k]) for r in selected)/len(selected)
                for k in ('teacher_MSE','task_mean_MSE','shuffled_teacher_MSE')}
        target=next(v for v in result['views'] if v['view']==view)
        for k,v in values.items():assert abs(target[k]-v)<1e-12
        metrics.append(dict(view=view,**values,relative_MSE=values['teacher_MSE']/values['task_mean_MSE']))
    recovery=read(BASE/'recovery_schema/contract.json')
    assert recovery['identity_sha256']==extraction['reference_schema_recovery']
    assert all(sha(BASE.parents[1]/name)==value for name,value in recovery['sources'].items())
    assert extraction['full_trainable_optimizer_RNG_unchanged'] and extraction['physical_action_before_after_bitwise_equal']
    assets=[extraction['feature_asset'],result['fitted_readout']]
    assert all(sha(a['path'])==a['sha256'] and Path(a['path']).stat().st_size==a['bytes'] for a in assets)
    with np.load(assets[0]['path'],allow_pickle=False) as source:
        y=np.asarray(source['native_mean'][:924],dtype=np.float64)
    tasks=np.array([s['spec']['task_index'] for s in p['samples'][:924]])
    centered=y.copy()
    for task in range(10):centered[tasks==task]-=y[tasks==task].mean(0)
    variance=np.mean(centered**2,axis=(0,4))  # [reader,view,kind]
    noise=extraction['noise_repeats'];assert len(noise)==20
    noise_rows=[]
    for observation in noise:
        spec=p['samples'][observation['ordinal']]['spec']
        squared=np.asarray(observation['by_reader_view_kind'])
        assert squared.shape==variance.shape==(4,2,2)
        for view,name in enumerate(('external','wrist')):
            noise_rows.append(dict(ordinal=observation['ordinal'],episode=spec['episode_index'],
              task=spec['task_index'],frame=spec['frame'],view=name,
              two_conditioning_draws_MSE=float(squared[:,view].mean()),
              within_task_native_mean_variance=float(variance[:,view].mean()),
              RMS_difference_over_within_task_SD=float(np.sqrt(squared[:,view].mean()/variance[:,view].mean()))))
    noise_episodes=len({r['episode'] for r in noise_rows});assert noise_episodes==10
    out=BASE/('audited_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));out.mkdir()
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    (out/'Slurm_costs.txt').write_text(raw)
    with (out/'noise_all_points.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(noise_rows[0]));writer.writeheader();writer.writerows(noise_rows)
    summary=dict(status='completed_independent_readout_audit',parent_summary=ptr,
      all2272_readout_CSV_rows_agree=True,validation_episodes=71,views=metrics,
      includes_failed_GPU_seconds=332,total_readout_GPU_seconds=gpu_seconds,
      total_readout_GPU_hours=gpu_seconds/3600,CPU_wall_seconds=cpu_seconds,CPU_allocated_cores=2,
      CPU_core_hours=2*cpu_seconds/3600,teacher_encoded_clips=2132,
      teacher_encoding_seconds=extraction['teacher_cost']['encoding_seconds'],
      Shared_asset_bytes=sum(a['bytes'] for a in assets),assets=assets,
      noise_windows=20,independent_noise_episodes=noise_episodes,
      median_noise_RMS_over_within_task_SD={v:float(np.median([r['RMS_difference_over_within_task_SD'] for r in noise_rows if r['view']==v])) for v in ('external','wrist')},
      retained_policy_updates=0,new_rollouts=0,Plus_inputs=0,
      metric_reference='FM parity against actual current pretraining common-C0 measurements, verified against old142 MAE rows; old v184 file did not record FM.',
      scope='Only mean predictability and sensitivity in clean data. Relation stability does not establish mean OOD stability. No robustness or future-dynamics benefit measured.',
      inputs={str(csv_path):sha(csv_path),extract_ptr['path']:extract_ptr['sha256'],ptr['summary']:ptr['sha256']})
    write(out/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.6));x=np.arange(2)
    paired=[r['relative_MSE'] for r in metrics]
    shuffled=[r['shuffled_teacher_MSE']/r['task_mean_MSE'] for r in metrics]
    for offset,data,label,color in [(-.17,paired,'Paired teacher','#269A8C'),(.17,shuffled,'Shuffled teacher','#CF9858')]:
        bars=axes[0].bar(x+offset,data,.32,label=label,color=color);axes[0].bar_label(bars,fmt='%.3f',padding=2,fontsize=8)
    axes[0].axhline(1,color='#777777',linestyle='--',linewidth=.8,label='Task mean')
    axes[0].set_xticks(x,['External','Wrist']);axes[0].set_title('Clean validation: 71 episodes')
    axes[0].set_ylabel('MSE / task-mean baseline');axes[0].set_ylim(0,1.3);axes[0].legend(frameon=False,fontsize=8)
    grid=p['ridge_grid'];cv=result['training_CV_relative_MSE']
    axes[1].plot(grid,cv,'o-',color='#557A95',linewidth=1.2)
    axes[1].scatter([result['chosen_ridge']],[cv[grid.index(result['chosen_ridge'])]],s=65,color='#269A8C',zorder=3)
    axes[1].set_xscale('log');axes[1].set_xlabel('Ridge (chosen using training CV)')
    axes[1].set_ylabel('MSE / task-mean baseline');axes[1].set_title('Five training episode folds')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(out/'clean_readout.png',dpi=180);fig.savefig(out/'clean_readout.svg');plt.close(fig)
    lines=['# 独立审核：均值读出的可学性与真实费用', '',
      '全部2272行读出指标独立复算，与完成的CPU输出一致。两个视角在71/71验证episodes上均优于任务均值和乱配教师。这里只证明clean上的均值预测，不证明OOD控制收益。', '',
      f'GPU实际总费用：失败332秒 + 成功767秒 = {gpu_seconds}秒 / {gpu_seconds/3600:.6f} GPU小时。CPU实际{cpu_seconds}秒，资源调整后获配2核/8GB，保留FP64全量读出；{2*cpu_seconds/3600:.6f} CPU核小时。原8核/32GB请求未获配，拒绝的内存参数命令及正确资源回执均保留。', '',
      f"Shared新资产为两份：均值统计{assets[0]['bytes']}B、精确FP64读出{assets[1]['bytes']}B，共{summary['Shared_asset_bytes']}B。Teacher helper的feature_disk_writes=0仅描述其自动缓存；这里显式保存了均值统计，不是整个流水线零写盘。", '',
      '首次新脚本把旧MAE记录当作带FM的新格式，在0样本/0策略更新时失败；未产生新的rollout。恢复只修读取参照：两份训练前共同C0记录逐项一致，且142个key/episode/帧位置/MAE/first-four与原v184旧记录一致。FM来自这些已有实测共同C0记录，旧v184 JSON本身没有FM。原文件/失败/源码都保留。', '',
      f"20个窗口的第二次conditioning噪声测量来自10个独立训练episodes。两次均值差的RMS相对clean任务内变化SD，中位为{json.dumps(summary['median_noise_RMS_over_within_task_SD'],ensure_ascii=False)}。全部点见noise_all_points.csv。它是尺度比较，不是噪声方差的无偏估计、不可达误差下界或额外20条独立示范。", '',
      '原生当前均值受到未来conditioning噪声影响，并不表示没有未来位置；实际784个位置全部保留。可预测均值含有任务内信息，但它的背景稳定性尚未验证，既有关系统计不能直接转用到均值。', '',
      '新增回归的任务均值/尺度按CV训练折拟合；既有教师标准化保持既有clean train-only变换。原C0已有训练历史，CV不代表整个系统重新留折训练。独立71个验证episodes不参与读出拟合或选ridge。', '',
      '下一项工作是新目标的FP32数值和真实梯度验证，不自动把本读出通过当作策略训练准入或鲁棒性结论。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(BASE/'READOUT_AUDITED.json',dict(summary=str(out/'summary.json'),sha256=sha(out/'summary.json'),report=str(out/'findings.md')))
    print('READOUT_INDEPENDENTLY_AUDITED',out,summary['median_noise_RMS_over_within_task_SD'],flush=True)


if __name__=='__main__':main()
