"""Display every OOD case without treating methods or historical reuse as independent trials."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parent/'results'
with (ROOT/'cases.csv').open() as f:r=list(csv.DictReader(f))
groups=('Light Conditions','Background Textures','Sensor Noise')
cases=[v for g in groups for v in sorted((x for x in r if x['category']==g),key=lambda x:int(x['task']))]
methods=['native','whole_donor','fixed24','early_release','until_end','overdue']
names=['Original policy','Wrist policy alone','Switch for 24 steps','Return at detected grasp','Switch until trial end','Switch only when overdue']
v=np.array([[int(c[m]) for c in cases] for m in methods])
assert v.shape==(6,30)
fig,ax=plt.subplots(figsize=(12.2,3.65));fig.subplots_adjust(left=.21,right=.92,bottom=.25,top=.75)
ax.imshow(v,interpolation='nearest',aspect='auto',cmap=ListedColormap(['#e7e8e9','#007a70']),vmin=0,vmax=1)
ax.set_xticks(range(30),[c['task'] for c in cases],fontsize=8);ax.set_xlabel('LIBERO-10 task index')
ax.set_yticks(range(6),names,fontsize=9)
ax.set_xticks(np.arange(30)-.5,minor=True);ax.set_yticks(np.arange(6)-.5,minor=True)
ax.grid(which='minor',color='white',linewidth=1.4);ax.tick_params(which='both',length=0)
for s in ax.spines.values(): s.set_visible(False)
for k,n in enumerate(('Lighting','Background texture','Sensor noise')):
    ax.text(4.5+10*k,-.8,n,ha='center',va='bottom',fontsize=10,fontweight='bold')
for x in (9.5,19.5):ax.axvline(x,color='white',lw=4)
for y,n in enumerate(v.sum(1)):ax.text(30,y,f'{n}/30',va='center',fontsize=10)
ax.legend(handles=[Patch(color='#007a70',label='Success'),Patch(color='#e7e8e9',label='Failure')],ncol=2,loc='upper center',bbox_to_anchor=(.5,-.24),frameon=False,fontsize=9)
fig.suptitle('Direct control on 30 paired LIBERO-Plus development starts',fontsize=13,x=.52,y=.98,fontweight='bold')
for ext in ('png','pdf'):fig.savefig(ROOT/('paired_ood.'+ext),dpi=190,bbox_inches='tight')
plt.close(fig)
print('all failed',int(np.all(v==0,axis=0).sum()),'all succeeded',int(np.all(v==1,axis=0).sum()))
