"""CPU immutable partial learning curves; never selects checkpoints or launches GPU work."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
from v23.common import ROOT,HERE,read


def complete_rows(path):
    data=path.read_bytes();end=data.rfind(b'\n')+1;data=data[:end]
    return data,[json.loads(x) for x in data.splitlines()]


def csv_file(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    job=os.environ['SLURM_JOB_ID'];out=HERE/'monitoring'/f'curves_CPU_{job}';out.mkdir(exist_ok=False)
    shutil.copyfile(__file__,out/'analysis_source.py')
    old=ROOT/'alignment/v21/outputs/optical_background5000_attempt0'
    model_paths={'background_aug':old/'native_official_aug/seed0','uniform_memory':old/'native_official_memory/seed0',
        'balanced_memory':HERE/'outputs/time_balanced5000_attempt0/native_official_memory/seed0'}
    observed={};curves={};source_records=[];updates={}
    for setting,path in model_paths.items():
        for name in ['validation_curve.jsonl','updates.jsonl']:
            data,rows=complete_rows(path/name)
            (out/f'{setting}_{name}').write_bytes(data)
            source_records.append(dict(setting=setting,path=str(path/name),complete_prefix_sha256=hashlib.sha256(data).hexdigest(),
                rows=len(rows),source_is_live=(setting=='balanced_memory' and read(path/'status.json')['status']=='running')))
            if name.startswith('validation'):curves[setting]=rows
            else:updates[setting]=rows
        observed[setting]=dict(actual_updates=len(updates[setting]),actual_validation_steps=[r['step'] for r in curves[setting]])
    n=observed['balanced_memory']['actual_updates'];assert n>0
    maximum_val=max(observed['balanced_memory']['actual_validation_steps'])
    # Plot only equal-budget control prefixes: the actual newest new validation point.
    colors={'background_aug':'#8b8b8b','uniform_memory':'#377eb8','balanced_memory':'#e17824'}
    labels={'background_aug':'Background augmentation (reused)','uniform_memory':'Uniform Memory (reused)',
            'balanced_memory':'Time-balanced Memory (new)'}
    figdir=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v23_time_balanced_weighting'/f'curves_CPU_{job}'
    figdir.mkdir(parents=True,exist_ok=False)
    metrics=[('mean_action_loss','Clean action FM'),('mean_photometric_action_loss','Photometric action FM'),
             ('mean_official_optical_action_loss','Official optical action FM'),('mean_background_action_loss','Procedural background action FM'),
             ('mean_video_loss','Clean future video FM'),('mean_alignment_loss','Unweighted moving-target Memory MSE')]
    fig,axes=plt.subplots(2,3,figsize=(12,6.4),layout='constrained');valrows=[]
    for ax,(key,title) in zip(axes.flat,metrics):
        for setting in model_paths:
            rows=[r for r in curves[setting] if r['step']<=maximum_val]
            ax.plot([r['step'] for r in rows],[r[key] for r in rows],marker='o',ms=4,color=colors[setting],label=labels[setting])
            valrows.extend(dict(setting=setting,step=r['step'],metric=key,value=r[key]) for r in rows)
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Loss');ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f'Partial fixed-20-window validation: observed through {maximum_val:,} updates\nRaw measured points; no checkpoint selection; Memory targets move with each model',fontsize=11)
    for suffix in ['png','pdf']:fig.savefig(figdir/f'validation_raw_points.{suffix}',dpi=160)
    plt.close(fig);csv_file(out/'validation_raw_points.csv',valrows)
    fig,axes=plt.subplots(2,3,figsize=(12,6.4),layout='constrained');raw=[]
    trainmetrics=[('clean_action_loss','Clean action FM'),('augmented_action_loss','Augmented action FM'),('video_loss','Future video FM'),
                  ('unweighted_alignment_loss','Unweighted Memory relative MSE'),('weighted_alignment_loss','Weighted Memory relative MSE (new only)'),('grad_norm','Pre-clip gradient norm')]
    for ax,(key,title) in zip(axes.flat,trainmetrics):
        for setting in model_paths:
            rows=[r for r in updates[setting] if r['step']<=n]
            if key=='weighted_alignment_loss' and setting!='balanced_memory':continue
            sourcekey='alignment_loss' if key=='unweighted_alignment_loss' and setting!='balanced_memory' else key
            rows=[r for r in rows if r.get(sourcekey) is not None]
            x=np.array([r['step'] for r in rows]);y=np.array([r[sourcekey] for r in rows])
            ax.scatter(x,y,s=2,color=colors[setting],alpha=.12)
            width=min(100,len(y))
            if width:
                smooth=np.convolve(y,np.ones(width)/width,mode='valid')
                ax.plot(x[width-1:],smooth,color=colors[setting],lw=1.4,label=labels[setting])
            raw.extend(dict(setting=setting,step=r['step'],metric=key,value=r[sourcekey]) for r in rows)
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Value');ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f'Actual training prefixes through {n:,} updates\nRaw points + trailing100-update visual guide; changing sampled windows, no convergence/control claim',fontsize=11)
    for suffix in ['png','pdf']:fig.savefig(figdir/f'training_raw_and_smooth.{suffix}',dpi=160)
    plt.close(fig);csv_file(out/'training_raw_points.csv',raw)
    weights=[]
    for row in updates['balanced_memory']:
        values=row['action_gradient_weights']
        weights.append(dict(step=row['step'],**{key:float(np.mean([r[key] for r in values])) for key in
            ['current_external','current_wrist','future_latent_external','future_latent_wrist']}))
    csv_file(out/'importance_raw.csv',weights)
    fig,ax=plt.subplots(figsize=(9,3.4),layout='constrained')
    for key in weights[0]:
        if key=='step':continue
        y=np.array([r[key] for r in weights]);width=min(100,len(y))
        ax.scatter([r['step'] for r in weights],y,s=1,alpha=.1)
        ax.plot(np.arange(width,n+1),np.convolve(y,np.ones(width)/width,'valid'),label=key.replace('_',' '))
    ax.set(title='Training-only importance: eight memories pooled, raw + trailing100 guide',xlabel='Optimizer updates',ylabel='Mean normalized token weight')
    ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2)
    for suffix in ['png','pdf']:fig.savefig(figdir/f'importance_raw_and_smooth.{suffix}',dpi=160)
    plt.close(fig)
    comparisons=[]
    for control in ['background_aug','uniform_memory']:
        a=next(r for r in curves[control] if r['step']==maximum_val)
        b=next(r for r in curves['balanced_memory'] if r['step']==maximum_val)
        for key,title in metrics:
            comparisons.append(dict(control=control,step=maximum_val,metric=key,control_value=a[key],weighted_value=b[key],
                difference_percent=100*(b[key]/a[key]-1) if a[key] else None))
    csv_file(out/'equal_step_contrasts.csv',comparisons)
    result=dict(state='completed_CPU_partial_learning_curve_snapshot',CPU_job=job,checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        observed=observed,equal_step_validation_budget=maximum_val,sources=source_records,figures=str(figdir),
        comparisons=comparisons,AI_image_review='pending actual inspection',human_reviews=0,new_control_success_rate=None,
        limits='Fixed20 windows only;142-window endpoints are separate and not yet measured for new model. '
            'Raw measured points retained; moving-model teacher MSE is not a shared fixed target. Validation losses are not success rates. '
            'No plateau inference from an early partial curve, no checkpoint selection, no method changes.',goal_achieved=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v23 实际学习曲线','',f'新方法实际完成{n}次更新，验证目前到{maximum_val}步；旧对照只读复用相同步数前缀。',
        '全部原始测量与训练raw点保留；平滑仅辅助显示。新模型尚无闭环成功率，也未判定收敛。',
        'Memory验证仍为各模型自己的移动目标，不能作为统一教师的学习程度横向排名。142窗口补测尚未执行。','',
        '| Metric | vs background augmentation | vs uniform Memory |','|---|---:|---:|']
    for key,title in metrics:
        a=next(r for r in comparisons if r['control']=='background_aug' and r['metric']==key)
        b=next(r for r in comparisons if r['control']=='uniform_memory' and r['metric']==key)
        lines.append(f"| {title} | {a['difference_percent']:+.2f}% | {b['difference_percent']:+.2f}% |")
    lines+=['',f'图表：{figdir}','',result['limits']]
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2))


if __name__=='__main__':main()
