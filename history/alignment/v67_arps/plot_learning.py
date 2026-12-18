"""CPU-only all measured training curves; no checkpoint selection or new evaluation."""
import csv,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v67_learning')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from v34 import safe_storage
from .common import BASE,ASSETS,ARMS,location,now,sha,write

def main():
    safe_storage.BASE=BASE;safe_storage.storage_check(50_000_000)
    output=ASSETS/'learning_complete';output.mkdir(exist_ok=False);(BASE/'learning_complete').symlink_to(output,target_is_directory=True)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained');colors=['#64748b','#d97706','#2563eb'];summary={}
    for arm,color in zip(ARMS,colors):
        proof=json.loads((BASE/f'{arm}_20000_verified.json').read_text());assert proof['status']=='completed'
        rows=[];points=[]
        for target in [5000,10000,15000,20000]:
            folder=location(arm,target)
            rows += [json.loads(s) for s in (folder/'updates.jsonl').read_text().splitlines()]
            for p in sorted(folder.glob('validation_*.json')):
                j=json.loads(p.read_text());assert j['windows']==142 and j['episodes']==71
                points.append(dict(step=int(p.stem.split('_')[-1]),action_loss=j['mean_action_loss'],representation_loss=j['mean_representation_loss'],source=str(p)))
        assert [r['step'] for r in rows]==list(range(1,20001))
        fields=['step','sample','episode_index','task_index','action_loss','representation_loss','video_loss','alignment_weight','grad_norm','seconds','peak_allocated_bytes','innovation_weight']
        with (output/(arm+'_raw.csv')).open('w') as stream:
            w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in rows)
        with (output/(arm+'_validation.csv')).open('w') as stream:
            w=csv.DictWriter(stream,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
        for ax,field in zip(axes[0],['action_loss','video_loss','representation_loss']):
            if field=='representation_loss' and arm=='none':continue
            valid=[r for r in rows if r[field] is not None];x=[r['step'] for r in valid];y=[r[field] for r in valid]
            ax.plot(x,y,color=color,lw=.3,alpha=.12)
            ax.plot(x[99:],np.convolve(y,np.ones(100)/100,mode='valid'),color=color,label=arm,lw=1)
        axes[1,0].plot([p['step'] for p in points],[p['action_loss'] for p in points],'o-',color=color,ms=3,label=arm)
        if arm!='none':
            ax=axes[1,1 if arm=='current' else 2]
            ax.plot([p['step'] for p in points],[p['representation_loss'] for p in points],'o-',color=color,ms=3,label=arm)
        summary[arm]=dict(actual_updates=len(rows),raw_validation_points=points,coverage_episodes=proof['train_episodes'],coverage_windows=proof['train_windows'],summed_update_seconds=sum(r['seconds'] for r in rows))
    titles=['Action training / FM','Video training / FM','Representation training / different targets','Action validation / 142 windows','Current-teacher validation','Future + change validation']
    for ax,title in zip(axes.flat,titles):ax.set(title=title,xlabel='Optimizer updates',ylabel='Loss');ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    fig.suptitle('Clean LIBERO10 / three matched state interfaces / actual20k\nRaw points retained;100-point guide;duplicate segment-boundary measurements retained; no OOD claim')
    for ext in ['png','pdf']:fig.savefig(output/f'learning_curves.{ext}',dpi=150)
    plt.close(fig)
    write(output/'summary.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],arms=summary,
        representation_losses_not_ranked_across_target_definitions=True,missing_video_validation='unavailable, not measured',innovation_weight=0,new_rollouts=0))
    write(BASE/'learning_completed.json',dict(status='completed',summary_sha256=sha(output/'summary.json')))
if __name__=='__main__':main()
