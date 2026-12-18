"""CPU plots of every raw training/validation point after real full admission."""
import csv
import datetime
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v24.common import HERE, ROOT, read, sha
from v21.training_common import completed


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    job=os.environ['SLURM_JOB_ID'];proof=read(HERE/'full_admission.json')
    assert proof['passed'];completed(proof['CPU_job'])
    plan=read(HERE/'plan.json')
    new=HERE/'outputs'/plan['labels']['full']/'native_official_memory/seed0'
    controls=ROOT/'alignment/v21/outputs/optical_background5000_attempt0'
    roots={'Background augmentation':controls/'native_official_aug/seed0',
           'Uniform Memory':controls/'native_official_memory/seed0','Velocity + Memory':new}
    raw={};sources={};updates=[]
    for label,directory in roots.items():
        path=directory/'validation_curve.jsonl';raw[label]=[json.loads(x) for x in path.read_text().splitlines()]
        sources[str(path)]=sha(path)
        assert [r['step'] for r in raw[label]]==[0,500,1000,2000,2500,3500,5000]
    for key in ['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss']:
        assert len({r[0][key] for r in raw.values()})==1
    path=new/'updates.jsonl';updates=[json.loads(x) for x in path.read_text().splitlines()]
    assert len(updates)==5000 and [r['step'] for r in updates]==list(range(1,5001))
    sources[str(path)]=sha(path);sources[str(HERE/'full_admission.json')]=sha(HERE/'full_admission.json')
    sources[str(Path(__file__).resolve())]=sha(Path(__file__).resolve())
    report=HERE/'monitoring'/f'curves_CPU_{job}';report.mkdir(exist_ok=False)
    assets=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v24_matched_velocity_consistency'/f'curves_CPU_{job}'
    assets.mkdir(parents=True,exist_ok=False)
    def write_csv(name,rows):
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (report/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,keys);writer.writeheader();writer.writerows(rows)
    valrows=[dict(setting=label,**r) for label,rows in raw.items() for r in rows]
    write_csv('validation_all_raw.csv',valrows)
    fields=['step','sample','action_loss','clean_action_loss','augmented_action_loss','alignment_loss',
            'velocity_consistency_loss','weighted_velocity_loss','video_loss','grad_norm','seconds','peak_allocated_bytes']
    write_csv('training_all_raw.csv',[{k:r.get(k) for k in fields} for r in updates])
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    figures=[]
    def save(fig,name):
        for suffix in ['png','pdf']:
            p=assets/f'{name}.{suffix}';fig.savefig(p,dpi=180,bbox_inches='tight');figures.append(str(p))
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    metrics=[('mean_action_loss','Clean action FM'),('mean_background_action_loss','Background action FM'),
             ('mean_official_optical_action_loss','Official optical action FM'),('mean_video_loss','Original video FM')]
    for ax,(key,title) in zip(axes.flat,metrics):
        for label,rows in raw.items():ax.plot([r['step'] for r in rows],[r[key] for r in rows],'o-',label=label,markersize=4)
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Fixed validation loss');ax.grid(alpha=.2)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3)
    save(fig,'validation_common_raw')
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    for prefix,label in [('photometric','Photometric'),('background','Background'),('official_optical','Official optical')]:
        rows=raw['Velocity + Memory'];ax.plot([r['step'] for r in rows],[r['mean_'+prefix+'_velocity_consistency'] for r in rows],'o-',label=label)
    ax.set(title='Matched velocity consistency: new model only',xlabel='Optimizer updates',ylabel='Valid-element FP32 MSE')
    ax.grid(alpha=.2);ax.legend();save(fig,'velocity_validation_raw')
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for ax,(key,title) in zip(axes.flat,[('action_loss','Action FM'),('video_loss','Video FM'),
                   ('alignment_loss','Moving-target Memory MSE'),('velocity_consistency_loss','Moving-target velocity MSE')]):
        values=np.asarray([r[key] if r[key] is not None else np.nan for r in updates],dtype=float)
        x=np.arange(1,5001);smooth=[]
        for i in range(5000):
            part=values[max(0,i-99):i+1];valid=part[np.isfinite(part)]
            smooth.append(float(valid.mean()) if len(valid) else np.nan)
        ax.plot(x,values,alpha=.2,lw=.5,label='All raw points');ax.plot(x,smooth,lw=1.2,label='Mean of up to 100 updates')
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Training loss',ylim=(0,float(np.nanmax(values))*1.06));ax.grid(alpha=.2)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=2)
    save(fig,'training_raw_and_smooth')
    (report/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    summary=dict(state='CPU_plots_generated_not_AI_viewed',CPU_job=job,checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        validation_points_per_model=7,new_raw_updates=5000,control_velocity_curves='unavailable; never recomputed or fabricated',
        sources_sha256=sources,figures=figures,figure_sha256={p:sha(p) for p in figures},new_GPU_jobs=0,new_rollouts=0)
    (report/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (HERE/'monitoring/curves_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# v24完整学习进展','',
        '独立C0固定5,000更新和CPU恢复终审已实际完成。此报告只整理现有测量，不进行新GPU计算、训练或rollout。图表已生成，尚未实际AI查看；原始点和CSV全部保留。','',
        '| 设置 | 更新 | Clean FM | Background FM | Optical FM | Video FM |',
        '|---|---:|---:|---:|---:|---:|']
    for label,rows in raw.items():
        for r in rows:lines.append('| '+label+' | '+str(r['step'])+' | '+' | '.join(f"{r[k]:.9f}" for k,_ in metrics)+' |')
    rows=raw['Velocity + Memory'];a,b=rows[-2:]
    lines+=['','最后3,500→5,000实测相对变化：']
    for key,title in metrics:
        lines.append(f"- {title}: {100*(b[key]/a[key]-1):+.4f}%")
    lines+=['','以上仅描述有限原始点；不凭训练下降宣布验证收敛或继续训练。Memory及速度教师均随模型移动，不当作相同固定教师下的跨模型排名。新项对照的完整速度曲线未实际补测，标为unavailable。',
            '','同一窗口四次diffusion重复不计独立示范。全部308训练episode／1987窗口与71保留验证episode的划分保持，曲线使用其中固定20窗口，不冒称142窗口端点。',
            '','闭环成功率请以独立CPU终审的evaluation/summary.json为准，此处不根据loss宣称OOD收益。平滑仅辅助展示，全部5000 raw点和7个validation点可追溯。',
            '',f"图表路径：{assets}",f"原始CSV与输入哈希：{report}"]
    (HERE/'learning_progress.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['sources_sha256','figure_sha256']},indent=2))


if __name__=='__main__':main()
