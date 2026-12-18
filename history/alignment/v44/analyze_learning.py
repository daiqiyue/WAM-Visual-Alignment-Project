"""Actual train/held-out curves, keeping the zero-change target reference."""
from argparse import ArgumentParser
import csv
import json
import os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v44_learning')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v34 import safe_storage
from .common import BASE,SHARED,now,location,write
from .full_driver import execution_plan


def main():
    parser=ArgumentParser();parser.add_argument('--through',type=int,required=True,choices=[5000,10000,15000,20000]);args=parser.parse_args()
    identity=execution_plan();rows=[];points=[]
    for step in range(5000,args.through+1,5000):
        proof=json.loads((BASE/f'endpoint_{step}_verified.json').read_text());assert proof['status']=='completed'
        folder=location('delta',f'full{step}')
        rows.extend(json.loads(line) for line in (folder/'updates.jsonl').read_text().splitlines())
        points.extend(proof['points'])
    assert [r['step'] for r in rows]==list(range(1,args.through+1))
    points.sort(key=lambda r:r['step']);assert len({r['step'] for r in points})==len(points)
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000)
    output=SHARED/'assets/cosmos_visual_alignment/v44_temporal_delta'/f'learning_at{args.through}'
    output.mkdir(parents=True,exist_ok=False);(BASE/f'learning_at{args.through}').symlink_to(output,target_is_directory=True)
    columns=['step','sample','task_index','episode_index','action_loss','video_loss','alignment_loss','delta_loss','zero_change_loss','delta_weight']
    with (output/'raw_training.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows({k:r[k] for k in columns} for r in rows)
    columns=['step','mean_action_loss','mean_alignment_loss','mean_delta_loss','mean_zero_change_loss','episodes','windows']
    with (output/'validation.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows({k:r[k] for k in columns} for r in points)
    fig,axes=plt.subplots(2,4,figsize=(14,6.5),layout='constrained')
    for axis,field,title in zip(axes[0],['action_loss','video_loss','alignment_loss','delta_loss'],
                               ['Action /FM','Video /FM','Theia patch /cosine loss','Temporal delta /normalizedMSE']):
        valid=[r for r in rows if r[field] is not None]
        axis.plot([r['step'] for r in valid],[r[field] for r in valid],color='#2563eb',alpha=.15,lw=.3)
        if len(valid)>=100:axis.plot([r['step'] for r in valid][99:],np.convolve([r[field] for r in valid],np.ones(100)/100,mode='valid'),color='#2563eb',lw=1)
        axis.set(title=title,xlabel='Optimizer updates',ylabel='Loss')
        if field=='delta_loss':
            null=[r['zero_change_loss'] for r in rows]
            axis.plot([r['step'] for r in rows][99:],np.convolve(null,np.ones(100)/100,mode='valid'),color='#64748b',ls='--',lw=1)
            axis.set_yscale('symlog',linthresh=1)
    for axis,field,title in zip(axes[1,:3],['mean_action_loss','mean_alignment_loss','mean_delta_loss'],
                               ['Held-out action /142','Held-out patch /142','Held-out delta /142']):
        axis.plot([p['step'] for p in points],[p[field] for p in points],'o-',color='#2563eb',ms=3)
        axis.set(title=title,xlabel='Optimizer updates',ylabel='Loss')
        if field=='mean_delta_loss':axis.plot([p['step'] for p in points],[p['mean_zero_change_loss'] for p in points],'s--',color='#64748b',ms=3,label='Zero change /same target');axis.legend(fontsize=7)
    axes[1,3].axis('off');axes[1,3].text(.04,.9,'308 clean train episodes\n71 held-out episodes /142windows\nRaw points retained\n100 measured-point mean:guide only\nNo video-validation curve\nNo control claim from loss',va='top',fontsize=9)
    for axis in axes.flat:axis.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Warm Theia + temporal difference ·actual through{args.through:,} updates ·one seed',fontsize=10)
    for ext in ['png','pdf']:fig.savefig(output/('curves.'+ext),dpi=160)
    plt.close(fig)
    write(output/'summary.json',dict(status='completed',utc=now(),through=args.through,execution_plan_sha256=identity['identity_sha256'],validation=points,
        raw_training_points=len(rows),video_validation='unavailable',no_control_benefit_claim=True))
    (BASE/'learning_progress.md').write_text(f'# 时间差分对齐：实际{args.through}步曲线\n\n[曲线](learning_at{args.through}/curves.png) · [原始点与验证](learning_at{args.through}/summary.json)\n\n全部训练原始点保留，平滑只辅助展示。delta与zero-change使用相同归一化目标，不能与不同量纲的cosine直接排名。验证仅71个独立episodes，控制收益另看闭环。\n')


if __name__=='__main__':main()
