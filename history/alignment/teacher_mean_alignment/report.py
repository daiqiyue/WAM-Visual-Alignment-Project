"""Summarize only completed, independently audited matched20k development."""
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess

from .study_common import BASE,ARMS,read,write,sha,done
from .train import checked

LABELS=dict(mean_none='No mean loss',mean_task='Task-mean target',mean_teacher='V-JEPA2 mean target')
GROUPS=('Clean','OOD','Light Conditions','Background Textures','Sensor Noise')


def selected(rows,group):
    return [r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    job=os.environ['SLURM_JOB_ID'];out=BASE/('report_CPU_'+job);out.mkdir()
    rows=[];training=[];validation=[];sources={};gpu_jobs=set()
    qp=read(BASE/'QUALIFICATION_VERIFIED.json');assert sha(qp['path'])==qp['sha256'];qualification=read(qp['path'])
    gpu_jobs.add(qualification['GPU_job'])
    gpu_jobs.update(qualification.get('GPU_jobs',[]))
    for arm in ARMS:
        p=checked(arm);pointer=read(BASE/f'{arm}_TRAINING_VERIFIED.json');done(pointer['job'])
        assert sha(pointer['path'])==pointer['sha256'];verified=read(pointer['path'])
        assert verified['full20000_schedule_exact'] and verified['plan']==p['identity_sha256'];gpu_jobs.add(verified['GPU_job'])
        sources[pointer['path']]=pointer['sha256']
        namespace=BASE/'evaluations'/arm/'development';dispatch=read(namespace/'dispatch.json')
        assert dispatch['status']=='both_fixed_endpoints_independently_verified';done(dispatch['cpu_job'])
        summary=read(namespace/'summary.json');eval_plan=read(namespace/'plan.json')
        assert summary['plan']==eval_plan['identity_sha256'] and len(summary['rows'])==140
        assert eval_plan['point']['step']==30000 and eval_plan['point']['receipt']==verified['result']['checkpoint']
        assert [r['case_id'] for r in summary['rows']]==p['development']['cases']
        assert all(sha(path)==value for path,value in summary['proof_sources'].items())
        sources.update(summary['proof_sources']);sources[str(namespace/'summary.json')]=sha(namespace/'summary.json')
        rows+=summary['rows'];gpu_jobs.update(dispatch['jobs'].values())
        q=qualification['results'][arm]
        traces=[q['updates_path']]+[read(s['path'])['updates_path'] for s in verified['result']['segments']]
        for path in traces:
            points=[json.loads(line) for line in Path(path).read_text().splitlines()]
            training.extend(dict(arm=arm,**point) for point in points);sources[path]=sha(path)
        for point in verified['validation']:
            value=read(point['path']);offset=int(Path(point['path']).stem.split('_')[-1])-10000
            validation.append(dict(arm=arm,new_updates=offset,action_fm=value['action_fm'],mae=value['action_mae'],
                teacher_mean_MSE_external=value['teacher_mean_MSE'][0],teacher_mean_MSE_wrist=value['teacher_mean_MSE'][1],
                task_mean_MSE_external=value['task_mean_MSE'][0],task_mean_MSE_wrist=value['task_mean_MSE'][1],source=point['path']))
            sources[point['path']]=point['sha256']
    assert len(rows)==420 and len(training)==60000
    assert len({(r['arm'],r['case_id']) for r in rows})==420
    metrics=[];contrasts={}
    for group in GROUPS:
        group_rows=selected(rows,group)
        for arm in ARMS:
            own=[r for r in group_rows if r['arm']==arm]
            metrics.append(dict(arm=arm,group=group,successes=sum(r['success'] for r in own),trials=len(own)))
        contrast={}
        for arm,control in (('mean_teacher','mean_none'),('mean_task','mean_none'),('mean_teacher','mean_task')):
            a={r['case_id']:r for r in group_rows if r['arm']==arm};b={r['case_id']:r for r in group_rows if r['arm']==control}
            assert a.keys()==b.keys()
            wins=[key for key in a if a[key]['success'] and not b[key]['success']]
            losses=[key for key in a if not a[key]['success'] and b[key]['success']]
            contrast[arm+'_vs_'+control]=dict(cases=len(a),wins=wins,losses=losses,net_percentage_points=100*(len(wins)-len(losses))/len(a))
        contrasts[group]=contrast
    raw=subprocess.check_output(['sacct','-D','-X','-n','-P','-j',','.join(sorted(gpu_jobs)),
        '-o','JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    (out/'Slurm_GPU_allocations.txt').write_text(raw)
    costs=[]
    for line in raw.splitlines():
        if not line.strip():continue
        identifier,name,state,exitcode,elapsed,tres=line.split('|')[:6]
        count=next((int(part.split('=',1)[1]) for part in tres.split(',') if part.startswith('gres/gpu=')),0)
        assert count==1 and state in ('COMPLETED','REQUEUED','FAILED'),line
        costs.append(dict(job=identifier,name=name,state=state,exitcode=exitcode,elapsed_seconds=int(elapsed),GPU_seconds=int(elapsed)*count))
    result=dict(status='completed',CPU_job=job,utc=datetime.now(timezone.utc).isoformat(),new_rollouts=420,
        metrics=metrics,contrasts=contrasts,proof_sources=sources,GPU_allocations=costs,
        selected_study_GPU_seconds=sum(r['GPU_seconds'] for r in costs),
        prior_mean_preparation_GPU_seconds_including_failure=1289,prior_readout_CPU_seconds=319,prior_readout_CPU_cores=2,
        prior_cost_scope='Mean feasibility failed332s+recovered767s+gradient190s; exclude old paired studies and v3.',
        scope='Single seed, exposed LIBERO10/Long Plus visual development; not full/unseen benchmark. Same new20k clean schedule and budget.',
        causal_limit='Teacher vs task target has same lambda, not necessarily same initial gradient strength. No visual/latent augmentation or Plus training; no inference teacher.')
    write(out/'summary.json',result)
    for filename,items in (('rollouts.csv',rows),('success_rates.csv',metrics),('validation_raw.csv',validation),('training_raw.csv',training)):
        keys=sorted(set().union(*(row.keys() for row in items)))
        with (out/filename).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(items)
    x=np.arange(len(GROUPS));fig,axis=plt.subplots(figsize=(9,4.5))
    for n,arm in enumerate(ARMS):
        values=[next(r for r in metrics if r['arm']==arm and r['group']==g) for g in GROUPS]
        bars=axis.bar(x+(n-1)*.24,[100*r['successes']/r['trials'] for r in values],.24,label=LABELS[arm])
        axis.bar_label(bars,labels=[f"{100*r['successes']/r['trials']:.1f}%" for r in values],fontsize=7,padding=3)
    axis.set_xticks(x,['Clean','OOD','Lighting','Background','Sensor']);axis.set_ylim(0,117)
    axis.set_ylabel('Success rate (%)');axis.legend(frameon=False,ncol=3,fontsize=8)
    fig.tight_layout();fig.savefig(out/'success_rates.png',dpi=180);fig.savefig(out/'success_rates.svg');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for arm in ARMS:
        own=sorted([r for r in validation if r['arm']==arm],key=lambda r:r['new_updates'])
        for axis,key,title in zip(axes.flat,('action_fm','mae','teacher_mean_MSE_external','teacher_mean_MSE_wrist'),
            ('Validation action flow loss','Validation normalized action MAE','External teacher-mean MSE','Wrist teacher-mean MSE')):
            axis.plot([r['new_updates'] for r in own],[r[key] for r in own],'-o',markersize=3,label=LABELS[arm])
            axis.set_title(title);axis.set_xlabel('New optimizer updates');axis.grid(alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'validation_losses.png',dpi=180);fig.savefig(out/'validation_losses.svg');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for arm in ARMS:
        own=sorted([r for r in training if r['arm']==arm],key=lambda r:r['step'])
        for axis,key,title in zip(axes.flat,('action','video','reference_loss','mean_loss'),
            ('Raw training action flow loss','Raw valid-future video flow loss','Raw fixed-reference loss','Raw auxiliary mean loss')):
            points=[r for r in own if r.get(key) is not None]
            if points:axis.plot([r['step']-10000 for r in points],[r[key] for r in points],'.',markersize=.8,alpha=.25,label=LABELS[arm])
            axis.set_title(title);axis.set_xlabel('New optimizer updates');axis.grid(alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'training_losses_raw.png',dpi=180);plt.close(fig)
    table=['| Setting | Clean | OOD | Lighting | Background | Sensor |','|---|---|---|---|---|---|']
    for arm in ARMS:
        vals=[next(r for r in metrics if r['arm']==arm and r['group']==g) for g in GROUPS]
        table.append('| '+LABELS[arm]+' | '+' | '.join(f"{r['successes']}/{r['trials']} ({100*r['successes']/r['trials']:.1f}%)" for r in vals)+' |')
    (out/'findings.md').write_text('# 三组clean20k当前均值目标：已完成开发结果\n\n'+'\n'.join(table)+'\n\n'+
        '三组独立从共同v18410k及完整AdamW开始，训练20000不同clean窗口/308episodes；共同基座含既有clean腕部定位监督，发布基座曾见libero_all。保留原784-token与动作头、同8M可训练范围和beta1参考；无视觉/latent增强、无Plus训练、无在线教师。\n\n'+
        '最终checkpoint按训练前固定20k预算选定，没有按Plus结果选择。原始60000更新行和全部实际验证点保留。只报告seed0、已暴露的20clean+120Plus视觉开发案例/组；不是完整或未见LIBERO-Plus，不宣称普遍显著性。\n\n'+
        '逐例配对：`'+json.dumps(contrasts,ensure_ascii=False)+'`。教师相对任务均值对照用于解释输入依赖信息，但相同lambda不保证相同梯度强度。训练loss下降、读出改善不能直接当作OOD收益。\n\n'+
        f"本研究资格+三组训练+新开发评测实际{result['selected_study_GPU_seconds']}GPU秒；均值准备另1289GPU秒，含旧失败。CPU拟合319秒×2core另记。Slurm所有分配原文保留；复用历史主研究不计为新seed。\n")
    write(BASE/'LATEST.json',dict(path=str(out/'summary.json'),sha256=sha(out/'summary.json'),report=str(out/'findings.md'),job=job))
    print('THREE_MEAN_CLEAN20K_DIRECT_DEVELOPMENT_REPORT_COMPLETED',flush=True)


if __name__=='__main__':main()
