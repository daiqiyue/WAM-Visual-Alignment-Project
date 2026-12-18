"""Plot task-level development localization errors, conditional on each snapshot."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
jobs=sys.argv[1:]
dest=root/('report_'+'_'.join(jobs))
assert dest.is_dir() and len(jobs)==3
baseline=list(csv.DictReader((root.parent/'grasp_plane_filter/results/cases.csv').open()))
colors=['#80878c','#2f678d','#a14720']
names=['Proprioception and time','Native action memory','DINOv2']
fig,axs=plt.subplots(1,3,figsize=(10,3.3),sharey=True,constrained_layout=True)
for ax,group,job,title in zip(axs,('validation','clean','plus'),jobs,('Clean demonstrations','Clean snapshots','Background snapshots')):
    rows=list(csv.DictReader((root/('GPU_'+job)/'cases.csv').open()))
    native=[r for r in rows if r['model']=='memory'];dino=[r for r in rows if r['model']=='dino']
    pose=[r for r in baseline if r['group']==group and r['model']=='pose_filtered']
    assert sorted(r['case'] for r in pose)==sorted(r['case'] for r in native)==sorted(r['case'] for r in dino)
    tasks=np.array([[np.mean([float(r['cm']) for r in arm if int(r['task'])==t]) for arm in (pose,native,dino)] for t in range(10)])
    for pts in tasks:ax.plot([0,1,2],pts,color='#c5c9cb',lw=.65,zorder=1)
    for i in range(3):
        ax.scatter(np.full(10,i),tasks[:,i],color=colors[i],s=15,alpha=.6,zorder=2)
        ax.scatter(i,tasks[:,i].mean(),s=57,edgecolor='black',facecolor=colors[i],marker='D',linewidth=.65,zorder=3)
    ax.set_xticks(range(3),['Pose','Native','DINOv2']);ax.set_xlim(-.3,2.3)
    ax.set_title(f'{title}\n{len(pose)} observations',fontsize=10)
    ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',color='0.91');ax.set_axisbelow(True)
axs[0].set_ylabel('Mean target-location error (cm)')
fig.supxlabel('Lines connect the same task. Diamonds show the equal-task mean.',fontsize=9)
fig.savefig(dest/'location_errors.png',dpi=190);fig.savefig(dest/'location_errors.pdf');plt.close(fig)
