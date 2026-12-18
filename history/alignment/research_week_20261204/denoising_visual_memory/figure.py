"""Plot measured substitutions and attributed error reductions."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent/'GPU_7552833'
with (HERE/'step_contributions.csv').open() as f:rows=list(csv.DictReader(f))
with (HERE/'subset_summary.csv').open() as f:summary=list(csv.DictReader(f))
def values(metric):return np.array([float(r['fraction'])*100 for r in rows if r['metric']==metric])
def counts(mask):return round(320*next(float(r['error']) for r in summary if r['metric']=='grip_binary' and int(r['mask'])==mask))
fig,axes=plt.subplots(1,2,figsize=(9,3.25),constrained_layout=True)
ax=axes[0];pos=np.arange(4);c1='#28577e';c2='#c37032'
for dx,label,color,data in [(-.18,'All action dimensions',c1,values('joint')),(.18,'Gripper command',c2,values('grip_binary'))]:
    ax.bar(pos+dx,data,.36,color=color,label=label)
ax.set_xticks(pos,['1','2','3','4']);ax.set_xlabel('Native denoising step');ax.set_ylabel('Share of recovered error (%)')
ax.set_ylim(0,105);ax.legend(frameon=False,fontsize=8,loc='upper left')
ax.set_title('Contribution across all 16 combinations',fontsize=10,loc='left')
ax=axes[1];labels=['All background','Clean at steps 1–3','Clean at step 4','All clean']
counts4=[counts(m) for m in (0,7,8,15)]
ax.barh(np.arange(4),counts4,color=['#70777a','#90a6b4',c1,'#c8d1d6'])
ax.set_yticks(np.arange(4),labels);ax.invert_yaxis();ax.set_xlim(0,75)
for y,v in enumerate(counts4):ax.text(v+1,y,str(v),va='center',fontsize=9)
ax.set_xlabel('Gripper disagreements / 320 planned steps')
ax.set_title('Same state, different visual memory',fontsize=10,loc='left')
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.tick_params(length=3)
fig.savefig(HERE/'flow_steps.pdf',bbox_inches='tight');fig.savefig(HERE/'flow_steps.png',dpi=180,bbox_inches='tight')
