"""Plot only CPU-audited actual qualification points; no full-data or control claim."""
from pathlib import Path
import csv
import json
import os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v44_fit4096_plot')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT,SHARED,now,sha,write
from v34 import safe_storage

BASE=ROOT/'alignment/v44'


def main():
    review=json.loads((BASE/'fit4096_review.json').read_text());assert review['all340_parameters_optimizer_RNG_nextupdate_verified']
    folders=[BASE/'outputs/delta_smallfit512_attempt1/warm_theia/seed0',BASE/'outputs/delta_smallfit2048_duration1/warm_theia/seed0',BASE/'outputs/delta_smallfit4096_duration2/warm_theia/seed0']
    rows=[json.loads(line) for folder in folders for line in (folder/'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(1,2049))
    points=review['points'];assert [p['step'] for p in points]==[0,256,512,1024,2048,3072,4096]
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000)
    out=SHARED/'assets/cosmos_visual_alignment/v44_temporal_delta/qualification_through4096_v1'
    out.mkdir(parents=True,exist_ok=False);(BASE/'qualification_through4096').symlink_to(out,target_is_directory=True)
    columns=['step','sample','task_index','episode_index','action_loss','video_loss','alignment_loss','delta_loss','zero_change_loss','delta_weight']
    with (out/'raw_train.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows({k:r[k] for k in columns} for r in rows)
    fig,axes=plt.subplots(2,3,figsize=(12,6.8),layout='constrained')
    for ax,field,title in zip(axes[0],['action_loss','alignment_loss','delta_loss'],['Training action FM','Training patch cosine loss','Training temporal-difference MSE']):
        ax.plot([r['step'] for r in rows],[r[field] for r in rows],color='#2563eb',alpha=.18,lw=.5)
        ax.plot([r['step'] for r in rows][19:],np.convolve([r[field] for r in rows],np.ones(20)/20,mode='valid'),color='#2563eb',lw=1)
        ax.set(title=title,xlabel='Total optimizer updates',ylabel='Loss')
        if field=='delta_loss':ax.axhline(1,color='#64748b',ls='--',lw=.9,label='Zero-change reference');ax.legend(fontsize=7)
    for ax,field,title in zip(axes[1,:2],['mean_action_loss','mean_delta_loss'],['Fixed action probes','Fixed temporal-difference probes']):
        for key,label,color in [('train_probe','4 training windows','#2563eb'),('validation','20 held-out windows','#d97706')]:
            ax.plot([p['step'] for p in points],[p[key][field] for p in points],'o-',color=color,ms=3,label=label)
        if field=='mean_delta_loss':ax.axhline(1,color='#64748b',ls='--',lw=.9,label='Zero change')
        ax.set(title=title,xlabel='Total optimizer updates',ylabel='Loss');ax.legend(fontsize=7)
    axes[1,2].axis('off');axes[1,2].text(.02,.95,'4 training windows / 4 episodes\n4,096 total updates; 1,024 exposures/window\n20 validation windows / 10 episodes\nActual raw points retained\n20-update mean is a visual guide\nNot full-data policy training\nTemporal error still exceeds zero change\nAction validation has not improved\nNo new control rollouts',va='top',fontsize=9)
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Theia temporal-difference qualification: actual through 4,096 updates',fontsize=11)
    for ext in ['png','pdf']:fig.savefig(out/('curves.'+ext),dpi=160)
    plt.close(fig)
    write(out/'summary.json',dict(status='completed',utc=now(),source_review_sha256=sha(BASE/'fit4096_review.json'),raw_updates=len(rows),points=points,
        train_distinct_windows=4,train_distinct_episodes=4,validation_episodes=10,video_validation='unavailable',no_control_benefit_claim=True))
    write(BASE/'qualification_through4096_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],result=str(out/'summary.json'),result_sha256=sha(out/'summary.json'),AI_review='notyetperformed'))


if __name__=='__main__':main()
