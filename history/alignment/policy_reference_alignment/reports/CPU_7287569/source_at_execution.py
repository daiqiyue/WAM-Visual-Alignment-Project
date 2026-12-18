"""Report all predeclared paired cases and raw learning points, never select them."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from .common import BASE,ROOT,ARMS,read,write,sha,done


def table(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore');w.writeheader();w.writerows(rows)


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    locked=read(BASE/'REPORT_SOURCE_LOCK.json')
    assert locked['selected_global_step']==15000
    assert all(sha(ROOT/path)==expected for path,expected in locked['sources'].items())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from v94_parallel_predictive_evaluation.result_audit.audit import paired
    from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
    out=BASE/'reports'/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir(parents=True)
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    contract=read(BASE/'development_contract.json')
    inputs={str(Path(__file__)):sha(__file__),str(BASE/'baseline_lineage/summary.json'):sha(BASE/'baseline_lineage/summary.json'),
            str(BASE/'REPORT_SOURCE_LOCK.json'):sha(BASE/'REPORT_SOURCE_LOCK.json')}
    rows=[]
    for arm in ARMS:
        folder=BASE/'evaluations'/arm/'development'
        dispatched=read(folder/'dispatch.json');done(dispatched['cpu_job'])
        assert dispatched['status']=='both_fixed_endpoints_independently_verified'
        path=folder/'summary.json';result=read(path);inputs[str(path)]=sha(path)
        current=[r for r in result['rows'] if r['arm']==arm]
        assert [r['case_id'] for r in current]==contract['case_ids']
        assert len(current)==140 and all(r['protocol_sha256']==contract['protocol_sha256'] for r in current)
        rows.extend(current)
    old_path=ROOT/'alignment/native_kv_weight_followup/development/summary.json';old=read(old_path)
    inputs[str(old_path)]=sha(old_path)
    for arm in ('contact_native_15k','kv_weight_stronger'):
        old_rows=[r for r in old['rows'] if r['arm']==arm]
        assert [r['case_id'] for r in old_rows]==contract['case_ids']
        assert all(r['protocol_sha256']==contract['protocol_sha256'] for r in old_rows)
        rows.extend(old_rows)
    labels={'contact_native_15k':'Continuation control','kv_weight_stronger':'+ K/V alignment',
            'reference_control':'+ Fixed reference','reference_and_KV':'+ Reference + K/V'}
    groups=('Clean','OOD','Light Conditions','Background Textures','Sensor Noise')
    metrics=[];contrasts={}
    for group in groups:
        selected=[r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        for arm,label in labels.items():
            a=[r for r in selected if r['arm']==arm]
            expected=20 if group=='Clean' else 120 if group=='OOD' else 40
            assert len(a)==expected
            metrics.append(dict(arm=arm,label=label,group=group,successes=sum(r['success'] for r in a),
                                trials=len(a),success_rate=sum(r['success'] for r in a)/len(a)))
        contrasts[group]=dict(**paired(selected,*ARMS),task_cluster_95pp=cluster_interval(selected,*ARMS))
    case_pairs=[]
    for case in contract['case_ids']:
        a,b=([r for r in rows if r['arm']==arm and r['case_id']==case][0] for arm in ARMS)
        case_pairs.append(dict(case_id=case,category=a['category'],suite=a['suite'],task_index=a['task_index'],
          reference_control_success=a['success'],reference_KV_success=b['success'],
          reference_control_steps=a['steps'],reference_KV_steps=b['steps'],
          relation='both_success' if a['success'] and b['success'] else 'alignment_win' if b['success'] else 'alignment_loss' if a['success'] else 'both_fail'))
    table(out/'success_rates.csv',metrics);table(out/'paired_new_cases.csv',case_pairs)
    colors=['#777777','#F5A742','#4C88B5','#269A8C'];x=np.arange(5);width=.19
    fig,ax=plt.subplots(figsize=(10,4))
    for j,(arm,label) in enumerate(labels.items()):
        vals=[next(m['success_rate']*100 for m in metrics if m['arm']==arm and m['group']==g) for g in groups]
        bars=ax.bar(x+(j-1.5)*width,vals,width,label=label,color=colors[j])
        ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
    ax.set_xticks(x,['Clean','OOD overall','Lighting','Background','Sensor noise']);ax.set_ylim(0,110)
    ax.set_ylabel('Success rate (%)');ax.spines[['top','right']].set_visible(False)
    ax.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.22))
    fig.tight_layout();fig.savefig(out/'success_rates.png',dpi=180);fig.savefig(out/'success_rates.svg');plt.close(fig)
    train_rows=[];val_rows=[]
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for j,arm in enumerate(ARMS):
        audit=read(BASE/f'{arm}_training_verified.json');done(audit['audit_job']);r=audit['result']
        q=read(BASE/'qualification_verified.json')['results'][arm]
        trace=[json.loads(line) for path in (q['updates_path'],r['updates_path']) for line in Path(path).read_text().splitlines()]
        assert len(trace)==5000 and [a['step'] for a in trace]==list(range(10001,15001))
        train_rows.extend(dict(arm=arm,**{k:a[k] for k in ('step','key','action','video','auxiliary','reference_loss','gradient_norm')}) for a in trace)
        for column,field in enumerate(('action','video','reference_loss')):
            xs=np.array([a['step'] for a in trace if a[field] is not None]);ys=np.array([a[field] for a in trace if a[field] is not None])
            axes[j,column].plot(xs,ys,lw=.5,alpha=.25,color=colors[2+j],label='Raw actual update')
            if len(ys)>=100:axes[j,column].plot(xs[99:],np.convolve(ys,np.ones(100)/100,mode='valid'),lw=1,color=colors[2+j],label='100 measured points mean')
            axes[j,column].set_title(labels[arm]+': '+field);axes[j,column].set_xlabel('Global update')
            axes[j,column].spines[['top','right']].set_visible(False)
        files=sorted((BASE/'training'/arm).glob('GPU_*/validation_*.json'))
        for path in files:
            val=read(path);inputs[str(path)]=sha(path)
            val_rows.append(dict(arm=arm,step=int(path.stem.split('_')[-1]),windows=len(val['windows']),episodes=val['episodes'],
              action_fm=val['action_fm'],action_mae=val['action_mae'],auxiliary=val['auxiliary'],source=str(path),source_sha256=sha(path)))
    fig.tight_layout();fig.savefig(out/'training_losses.png',dpi=180);fig.savefig(out/'training_losses.svg');plt.close(fig)
    table(out/'raw_training_losses.csv',train_rows);table(out/'validation_points.csv',val_rows)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for arm,color in zip(ARMS,colors[2:]):
        v=sorted([r for r in val_rows if r['arm']==arm],key=lambda r:r['step'])
        assert [r['step'] for r in v]==[10000,10016,11000,12500,15000]
        for ax,key in zip(axes,('action_fm','action_mae','auxiliary')):
            ax.plot([r['step'] for r in v],[r[key] for r in v],'o-',label=labels[arm],color=color)
            ax.set_title(key);ax.set_xlabel('Global update');ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False);fig.tight_layout();fig.savefig(out/'validation_losses.png',dpi=180);fig.savefig(out/'validation_losses.svg');plt.close(fig)
    summary=dict(status='completed',cpu_job=os.environ['SLURM_JOB_ID'],new_rollouts=280,reused_rollouts=280,
                 metrics=metrics,anchored_alignment_contrasts=contrasts,inputs=inputs,
                 scope='One training seed, previously exposed development subset, not unseen/full LIBERO-Plus.')
    write(out/'summary.json',summary)
    lines=['# 固定参考约束 × 当前 V-JEPA2 对齐：配对开发结果','',
      '两组独立从同一 v184 global10000 权重和完整 AdamW 继续5000步。保留原生784 tokens、8 reader、原动作/视频目标和动作头；训练仅clean LIBERO-10。发布预训练模型曾见过libero_all。此实验不是从头训练完整action head。共同v184包含已有clean腕部定位监督历史（1250个辅助槽、179个训练episodes、六任务），四格都继承该历史；本轮比较新增阶段的增量作用。继续训练对照不等于原始发布策略，参见baseline_lineage/findings.md。','',
      '两组共有固定共同起点策略的flow-velocity约束，权重1；仅K/V对齐权重分别0和0.01。推理移除教师和参考，没有新推理分支。','',
      '| 设置 | Clean | OOD | 光照 | 背景 | 传感器 |','|---|---|---|---|---|---|']
    for arm,label in labels.items():
        values=[next(m for m in metrics if m['arm']==arm and m['group']==g) for g in groups]
        lines.append('|'+label+'|'+'|'.join(f"{m['success_rate']*100:.1f}% ({m['successes']}/{m['trials']})" for m in values)+'|')
    lines+=['','原生和无参考K/V结果复用已完成的同初始化、同训练预算、同checkpoint协议和同案例结果；不是本轮新seed。主要比较是两个同样带参考约束的新组。',
      '',f'本轮新组逐案例配对与任务聚类区间：`{json.dumps(contrasts,ensure_ascii=False)}`。',
      '', '这是seed0、20clean及120已暴露LIBERO10/Long Plus视觉开发案例。成绩不能叫完整LIBERO-Plus或未见最终测试，不能据此宣称普遍显著性。',
      '', '训练/验证曲线保留全部真实点。辅助loss下降与控制收益分别报告，不把它们等同。GPU分配费用仍需与Slurm各次allocation记录核对，不以wall clock训练日志替代。',
      '', '新增结果不会混入v3正式表格。下一实验需由这里的配对控制结果和验证进展给出单一依据，当前报告不自动延长步数或改变教师/损失。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(BASE/'reports/LATEST.json',dict(status='completed',cpu_job=os.environ['SLURM_JOB_ID'],path=str(out/'summary.json'),sha256=sha(out/'summary.json'),report=str(out/'findings.md')))
    print('PAIRED_REFERENCE_ALIGNMENT_FULL_REPORT_COMPLETE',out,flush=True)


if __name__=='__main__':main()
