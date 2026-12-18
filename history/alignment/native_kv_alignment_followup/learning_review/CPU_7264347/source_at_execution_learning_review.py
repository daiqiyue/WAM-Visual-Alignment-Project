"""CPU-only descriptive review of actual locked-training observations.

Nothing here selects a checkpoint, modifies the experiment, or calls a model.
Each input is copied as an immutable snapshot, including live JSONL prefixes.
"""

import csv
from argparse import ArgumentParser
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

from .common import ARMS,BASE,ROOT,digest,done,read,sha,write


STEPS=(10000,10016,11000,12500,15000)
JOB='7262336'


def main(replay_from=None):
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    job=os.environ['SLURM_JOB_ID']
    out=BASE/'learning_review'/('CPU_'+job)
    out.mkdir(parents=True)
    snapshots=out/'source_snapshots'
    snapshots.mkdir()
    sources={}
    replay_sources=read(Path(replay_from)/'summary.json')['snapshots'] if replay_from else None
    def exists(path):
        return str(Path(path)) in replay_sources if replay_sources is not None else Path(path).exists()
    def capture(path,lines=False):
        path=Path(path)
        if replay_sources is not None:
            original=replay_sources[str(path)]
            raw=Path(original['snapshot']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==original['sha256']
        else:
            raw=path.read_bytes()
        excluded=0
        if lines and raw and not raw.endswith(b'\n'):
            complete=raw.rfind(b'\n')+1
            excluded=len(raw)-complete
            raw=raw[:complete]
        dest=snapshots/(f'{len(sources):03d}_'+path.name)
        dest.write_bytes(raw)
        sources[str(path)]=dict(snapshot=str(dest),sha256=hashlib.sha256(raw).hexdigest(),
                                prefix_bytes=len(raw),excluded_incomplete_trailing_bytes=excluded)
        return [json.loads(x) for x in raw.splitlines()] if lines else json.loads(raw)
    p=capture(BASE/'segmented_plan.json')
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for name,value in p['sources'].items():
        assert sha(ROOT/name)==value,name
    qualified=capture(BASE/'qualification_verified.json')['results'][ARMS[1]]
    baseline=capture(p['baseline_updates'],True)
    candidate=capture(qualified['updates_path'],True)
    assert len(baseline)==5000 and len(candidate)==16
    marker=BASE/'segmentation'/('boundary_'+JOB+'.json')
    directories=[]
    if exists(marker):
        boundary=capture(marker)
        first=capture(boundary['segment_receipt'])
        assert sha(boundary['segment_receipt'])==boundary['segment_receipt_sha256']
        directories.append(Path(first['updates_path']).parent)
    candidates=((BASE/'training').glob('GPU_'+JOB+'_attempt_*') if replay_sources is None else
                {Path(name).parent for name in replay_sources if Path(name).name=='updates.jsonl'
                 and Path(name).parent.name.startswith('GPU_'+JOB+'_attempt_')})
    attempts=sorted(candidates,key=lambda x:int(x.name.rsplit('_',1)[1]))
    assert attempts
    if attempts[-1] not in directories:
        directories.append(attempts[-1])
    for directory in directories:
        updates=directory/'updates.jsonl'
        if exists(updates):
            candidate.extend(capture(updates,True))
    for rows in (baseline,candidate):
        for actual,expected in zip(rows,p['schedule']):
            assert actual['step']==expected['index']+1 and actual['key']==expected['reference']['key']
    assert 16<=len(candidate)<=5000
    assert all(r['weight']==p['alignment_weight'] for r in candidate)
    latest=candidate[-1]['step']
    val=[]
    per_window=[]
    available={}
    for step in STEPS:
        matches=[directory/f'validation_{step}.json' for directory in directories
                 if exists(directory/f'validation_{step}.json')]
        if matches:
            assert len(matches)==1
            available[step]=capture(matches[0])
            val.append(dict(arm='joint_current_kv',step=step,**{k:v for k,v in available[step].items() if k!='windows'}))
            assert len(available[step]['windows'])==142 and available[step]['episodes']==71
            assert available[step]['auxiliary_windows']==20
            per_window.extend(dict(arm='joint_current_kv',step=step,**r) for r in available[step]['windows'])
    assert 10000 in available and 10016 in available
    control=None
    pointer=BASE/'offline_control_completed.json'
    if exists(pointer):
        control_plan=capture(BASE/'offline_control_plan.json')
        for name,value in control_plan['sources'].items():
            assert sha(ROOT/name)==value,name
        entry=capture(pointer)
        done(entry['job'])
        assert sha(entry['path'])==entry['sha256']
        control=capture(entry['path'])
        assert control['checkpoint_sha256']==p['matched_native_endpoint']['receipt']['sha256']
        assert control['checkpoint_step']==15000 and control['weights_unchanged']
        assert control['plan']==p['segmentation']['original_plan']
        assert control['optimizer_updates']==control['new_rollouts']==0
        score=control['scores']
        assert len(score['windows'])==142 and score['episodes']==71 and score['auxiliary_windows']==20
        original=capture(p['matched_native_endpoint']['validation'])
        assert [{k:r[k] for k in ('key','mae','first_four')} for r in score['windows']]==original['action_windows']
        assert score['action_mae']==original['action_mae'] and score['first_four']==original['first_four']
        val.append(dict(arm='matched_native',step=15000,**{k:v for k,v in score.items() if k!='windows'}))
        per_window.extend(dict(arm='matched_native',step=15000,**r) for r in score['windows'])
        write(out/'matched_control_readout_verified.json',dict(gpu_job=entry['job'],
              independent_cpu_job=job,checkpoint_sha256=control['checkpoint_sha256'],
              all142_archived_physical_action_errors_exact=True,auxiliary_windows=20,
              same_frozen_teacher_and_objective=True,optimizer_updates=0,new_rollouts=0))
    def table(name,rows,columns):
        with (out/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    train=[dict(arm=arm,step=r['step'],key=r['key'],action_fm=r['action'],video_fm=r['video'],
                auxiliary_kl=r['auxiliary'] if arm==ARMS[1] else None,
                alignment_weight=p['alignment_weight'] if arm==ARMS[1] else 0.)
           for arm,rows in ((ARMS[0],baseline),(ARMS[1],candidate)) for r in rows]
    table('training_points.csv',train,['arm','step','key','action_fm','video_fm','auxiliary_kl','alignment_weight'])
    table('validation_points.csv',val,['arm','step','action_fm','action_mae','first_four','auxiliary','episodes','auxiliary_windows'])
    table('validation_by_window.csv',per_window,['arm','step','index','key','episode','action_fm','mae','first_four','auxiliary'])
    plots(out,train,val,latest)
    c0=available[10000]
    last=available[max(available)]
    report=dict(cpu_job=job,utc=datetime.now(timezone.utc).isoformat(),plan=p['identity_sha256'],
                latest_logged_candidate_step=latest,actual_candidate_update_records=len(candidate),
                includes_saved_qualification_updates=16,logged_full_5000_update_sequence_complete=(latest==15000),
                observed_unique_windows=len({r['key'] for r in candidate}),
                observed_train_episodes=len({int(r['key'].split(':')[0][7:]) for r in candidate}),
                actual_validation_steps=sorted(available),planned_validation_steps=list(STEPS),
                missing_validation_steps=[s for s in STEPS if s not in available],
                validation_c0={k:v for k,v in c0.items() if k!='windows'},
                latest_validation={k:v for k,v in last.items() if k!='windows'},
                last_auxiliary_relative_change_percent=100*(last['auxiliary']/c0['auxiliary']-1),
                archived_native_final_readout_completed=control is not None,
                new_rollouts=0,new_control_success_rates=None,
                replay_from=str(replay_from) if replay_from else None,
                excluded_unrelated_native_training_contact_diagnostics=sum(r['auxiliary'] is not None for r in baseline),
                assessment='Too early to assess plateau; fixed15k final control comparison remains required.'
                    if latest<15000 else 'All5k update records present; checkpoint/audit and control results need separate verification.',
                snapshots=sources,analysis_source_sha256=sha(Path(__file__)))
    from .cost_accounting import collect
    costs=collect()
    write(out/'training_costs.json',costs)
    report['training_cost_accounting_complete']=costs['total_accounting_complete']
    report['total_new_trial_gpu_hours_before_evaluation']=costs['total_new_trial_gpu_hours']
    if control is not None:
        report['matched_native15k_validation']={k:v for k,v in control['scores'].items() if k!='windows'}
        report['baseline_readout_teacher_cost']=control['teacher_cost']
    if 15000 in available and control is not None:
        actual=available[15000]['windows'];other=control['scores']['windows']
        assert [(r['index'],r['key']) for r in actual]==[(r['index'],r['key']) for r in other]
        report['matched15k_mean_differences']={metric:mean(a[metric]-b[metric] for a,b in zip(actual,other)
                    if a[metric] is not None) for metric in ('action_fm','mae','first_four','auxiliary')}
    write(out/'summary.json',report)
    lines=[f'# 原生KV续训学习记录：实际观测至总step {latest}',
           '',f'分析时间：{report["utc"]}。本次CPU只读分析作业{job}；没有策略调用、训练或新增rollout。',
           '', '共同起点为既有v184的10k权重和完整AdamW。无新增对齐对照仅指本轮5000更新不加入KV损失，并不是未经后训练的原发布模型；两臂既有训练历史相同。',
           '',f'当前候选日志记录{len(candidate)}/5000次新增更新（包含原16次GPU资格），共{report["observed_train_episodes"]}条训练示范、{report["observed_unique_windows"]}个不同窗口。进行中的日志前缀不是最终checkpoint完成证明。',
           '',f'实际完整验证点：{sorted(available)}；尚未产生的固定点：{report["missing_validation_steps"]}。完整动作验证142窗口/71episodes，辅助目标仅20窗口/10episodes，不能混用分母。',
           '', '| 总step | 动作FM（142窗） | 动作MAE（142窗） | 原始对齐KL（20窗） |',
           '|---:|---:|---:|---:|']
    for row in val:
        label=f'{row["step"]}'+(' 无对齐对照' if row['arm']=='matched_native' else '')
        lines.append(f'| {label} | {row["action_fm"]:.9f} | {row["action_mae"]:.9f} | {row["auxiliary"]:.9f} |')
    lines+=['', '动作FM、视频FM和辅助KL是不同目标，不能将数值大小横向排名。训练图保留全部原始点；最近50个已执行该目标的观测均值仅辅助展示，跳过未执行的视频目标，不补零。旧基线日志的1250个非空auxiliary是零权重的接触诊断，来自另一组额外clean窗口，不能标成V-JEPA对齐KL；本表该列保持为空，仅展示实际重新测量的固定15k验证KL。验证图仅展示实际文件；灰色对照点是固定15k终点，候选到达相同步数前不能作为同预算方法比较。',
            '', '当前结论：'+report['assessment'],
            '', '没有新闭环成功率，不能由loss下降宣称OOD改善。沿用预先锁定的15k终点与20clean/120Plus开发清单，不根据中途验证或已暴露Plus结果改配置。',
            '', '[实际GPU分配成本](training_costs.json)区分已关闭分配与仍在运行的分配；自重新排队的各段由Slurm epilog相加，不能只拿sacct最近一段当作总时间。预备排错、资格探针与只读基线补测分别列出，不混入整个v3费用。',
            '', '[训练原始点与滚动均值](training_losses.png) · [实际固定验证点](validation_metrics.png) · [完整快照与指标](summary.json)。']
    (out/'learning_progress.md').write_text('\n'.join(lines)+'\n')
    write(BASE/'learning_review/LATEST.json',dict(path=str(out),cpu_job=job,summary_sha256=sha(out/'summary.json'),
          report_sha256=sha(out/'learning_progress.md'),latest_candidate_step=latest,new_rollouts=0))
    print('ACTUAL_NATIVE_KV_LEARNING_REVIEW_COMPLETED',job,latest,sorted(available),flush=True)


def plots(out,train,val,latest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(12,3.3))
    for ax,key,label in zip(axes,('action_fm','video_fm','auxiliary_kl'),
                            ('Action flow-matching loss','Video flow-matching loss','Alignment KL (weight 0.001)')):
        for arm,color,name in ((ARMS[0],'#888888','No added K/V loss'),(ARMS[1],'#1677b8','Current K/V alignment')):
            selected=[r for r in train if r['arm']==arm and r['step']<=latest and r[key] is not None]
            if not selected:
                continue
            x=np.array([r['step'] for r in selected]);y=np.array([r[key] for r in selected])
            ax.scatter(x,y,s=3,alpha=.16,color=color,rasterized=True)
            if len(y)>=50:
                ax.plot(x[49:],np.convolve(y,np.ones(50)/50,mode='valid'),color=color,lw=1.5,label=name)
        ax.set(xlabel='Total optimizer step',ylabel=label)
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Actual training observations; dots: raw, lines: 50 observed-loss mean',fontsize=11)
    fig.tight_layout()
    fig.savefig(out/'training_losses.png',dpi=180)
    fig.savefig(out/'training_losses.svg')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.3))
    for ax,key,label in zip(axes,('action_fm','action_mae','auxiliary'),
                           ('Validation action FM (142 windows)','Validation action MAE (142 windows)','Validation alignment KL (20 windows)')):
        for arm,color,name in (('joint_current_kv','#1677b8','Current K/V alignment'),('matched_native','#777777','No added K/V loss, fixed15k')):
            selected=sorted([r for r in val if r['arm']==arm],key=lambda r:r['step'])
            if selected:
                ax.plot([r['step'] for r in selected],[r[key] for r in selected],
                        marker='o',lw=1.3 if arm=='joint_current_kv' else 0,color=color,label=name)
        ax.set(xlabel='Total optimizer step',ylabel=label)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Observed clean-validation checkpoints only; no missing points estimated',fontsize=11)
    fig.tight_layout()
    fig.savefig(out/'validation_metrics.png',dpi=180)
    fig.savefig(out/'validation_metrics.svg')
    plt.close(fig)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--replay-from',type=Path)
    main(parser.parse_args().replay_from)
