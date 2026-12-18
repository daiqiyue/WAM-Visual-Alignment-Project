"""Figure and task-paired contrasts for the locked three-dimensional location benchmark."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
arms=['proprio_time','memory','dino']
groups=['validation','clean','plus']
names=['Clean validation','Clean snapshots','Background snapshots']
labels=['Robot state + time','State + native vision','State + DINOv2']
colors=['#586472','#286A9C','#AC5027']


def draw(folder):
    with (folder/'locations.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    rng=np.random.default_rng(7548957)
    assignments=rng.integers(0,10,(20000,10))
    contrasts=[]
    fig,ax=plt.subplots(figsize=(7.8,3.7),layout='constrained')
    for gi,g in enumerate(groups):
        group=[r for r in rows if r['group']==g]
        data={a:{r['case']:(int(r['task']),float(r['distance_cm'])) for r in group if r['arm']==a} for a in arms}
        for a in arms[:-1]:
            assert data[a].keys()==data['dino'].keys()
            delta={case:(task,val-data[a][case][1]) for case,(task,val) in data['dino'].items()}
            by=np.array([np.mean([v for t,v in delta.values() if t==j]) for j in range(10)])
            lo,hi=np.quantile(by[assignments].mean(axis=1),[.025,.975])
            contrasts.append(dict(group=g,contrast='dino minus '+a,n_cases=len(delta),n_tasks=10,
                                  pooled_delta_cm=np.mean([v for t,v in delta.values()]),task_mean_delta_cm=by.mean(),
                                  cluster_95_low_cm=lo,cluster_95_high_cm=hi,tasks_with_lower_error=int(sum(by<0))))
        for j,a in enumerate(arms):
            vals=data[a]
            by=np.array([np.mean([v for t,v in vals.values() if t==task]) for task in range(10)])
            xpos=gi+(j-1)*.20
            ax.scatter(xpos+np.linspace(-.025,.025,10),by,s=15,color=colors[j],alpha=.38,edgecolors='none')
            ax.scatter([xpos],[by.mean()],s=66,marker='D',color=colors[j],edgecolors='white',
                       linewidths=.8,label=labels[j] if gi==0 else None,zorder=3)
    ax.set_xticks(range(3),names)
    ax.set_ylabel('3D target error (cm)')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y',color='#E3E6E9',lw=.7);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,ncols=3,loc='upper center',bbox_to_anchor=(.5,1.19),handletextpad=.35,columnspacing=1)
    for ext in ['png','pdf']:
        fig.savefig(folder/('task_errors.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)
    with (folder/'task_contrasts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=contrasts[0]);w.writeheader();w.writerows(contrasts)
    print(contrasts[-2:])


if __name__=='__main__':
    draw(Path(sys.argv[1]))
