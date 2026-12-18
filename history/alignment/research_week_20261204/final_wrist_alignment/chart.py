"""One figure connecting held-out representation learning with real paired rollout outcomes."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

d=Path(__file__).resolve().parent
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
validation={r['arm']:r for r in load(d/'validation_summary.csv') if r['step']=='616'}
closed={(r['arm'],r['category']):r for r in load(d/'development/summary.csv')}
arms=['native','control','aligned','shuffled'];labels=['Native v184','Action only','DINO aligned','Shuffled target']
colors=['#75818b','#48738a','#b7582a','#719281']
fig,axes=plt.subplots(1,2,figsize=(9,3.3),constrained_layout=True)
pos=np.arange(4)
for ax,values,label in [(axes[0],[float(validation[a]['true_teacher_kl']) for a in arms],'Clean validation teacher KL ↓'),
                        (axes[1],[int(closed[a,'OOD']['success']) for a in arms],'OOD task successes / 30 ↑')]:
    ax.bar(pos,values,color=colors,width=.7);ax.set_xticks(pos,labels,rotation=19,ha='right')
    ax.set_title(label,loc='left',fontsize=10);ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(0,(30 if ax is axes[1] else max(values)*1.18))
    for i,v in enumerate(values):ax.text(i,v+ax.get_ylim()[1]*.012,str(int(v)) if ax is axes[1] else f'{v:.3f}',ha='center',va='bottom',fontsize=9)
fig.savefig(d/'alignment_and_control.pdf',bbox_inches='tight');fig.savefig(d/'alignment_and_control.png',bbox_inches='tight',dpi=180)
