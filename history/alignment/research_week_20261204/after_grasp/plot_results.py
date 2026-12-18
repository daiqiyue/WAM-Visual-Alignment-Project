from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
W=HERE.parent
def read(p):return json.loads(p.read_bytes())
def main():
    stages=read(W/'visual_placement/stages_7558104/verified.json')
    clean=read(W/'scene_visual/stable_7558264/verified.json')['scores']
    fig,(a,b)=plt.subplots(1,2,figsize=(10.5,3.7),gridspec_kw={'width_ratios':(1.6,1)},layout='constrained')
    for i,(name,label,color) in enumerate([('v184','Native v184','#404957'),('short_dino','Vision through grasp','#80a6a1'),('placement_dino','Vision through placement','#075958')]):
        x=np.arange(3)+(i-1)*.24
        y=[stages[name]['OOD'][k] for k in ('grasp','placed','complete')]
        bars=a.bar(x,y,.23,color=color,label=label);a.bar_label(bars,padding=2,fontsize=9)
    a.set_xticks(range(3),['First object\ngrasped','First placement\nheld at end','Whole task\ncomplete'])
    a.set_title('Exposed LIBERO-Plus development cases',fontsize=12)
    a.set_ylabel('Cases out of 30');a.set_ylim(0,35)
    a.legend(frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.34),ncol=3,handlelength=1)
    names=['Training\nmean','Shuffled\nlabels','Aligned\nDINOv2']
    bars=b.bar(range(3),[clean[k] for k in ('mean','shuffled','dino')],width=.65,color=['#727d86','#a7b0b8','#075958'])
    b.bar_label(bars,padding=2,fontsize=10);b.set_xticks(range(3),names);b.set_ylim(0,76)
    b.set_ylabel('Tasks completed out of 70');b.set_title('Clean demonstration starts',fontsize=12)
    b.axhline(55,ls='--',lw=1,color='#686868')
    b.text(.02,56,'Predeclared gate: 55',ha='left',va='bottom',fontsize=8,color='#555555')
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.tick_params(labelsize=9)
    for fmt in ('png','pdf'):fig.savefig(HERE/('control_results.'+fmt),dpi=170,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':main()
