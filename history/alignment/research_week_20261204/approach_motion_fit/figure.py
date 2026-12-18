"""Paired clean validation differences, with the task as the resampling unit."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .fit import HERE,save_csv

def table(p):
    with p.open() as f:return list(csv.DictReader(f))

def contrast(rows,metric,method,candidate,control):
    paired={}
    for r in rows:
        k=(int(r['task']),int(r['episode']),int(r['block']))
        paired.setdefault(k,{})[r[method]]=float(r[metric])
    assert len(paired)==210
    by_task=np.array([np.mean([v[candidate]-v[control] for (t,e,b),v in paired.items() if t==task]) for task in range(10)])
    samples=np.random.default_rng(777).choice(by_task,(20000,10)).mean(1)
    return (by_task.mean(),*np.quantile(samples,[.025,.975]))

def main():
    geo=table(HERE/'geometry_7551762/validation.csv')
    first=table(HERE/'results/windows.csv')
    timing=[r for r in table(HERE.parent/'time_matched_motion/results/windows.csv') if r['target']=='path4']
    direct=table(HERE.parent/'action_subspace/results/windows.csv')
    panels=[
        ('Object localization','DINOv2 minus reference (cm)',[
            (label,contrast(geo,'error_cm','method','dino',ref)) for ref,label in (
             ('memory','Native vision'),('dino_shuffled','Shuffled DINOv2'),('task_prior','Task prior'))],1),
        ('Translation control','DINOv2 policy minus native policy (MAE × 1,000)',[
            ('Eight-step motion',contrast(first,'mae','method','dino','native')),
            ('Four-step trajectory',contrast(timing,'mae','arm','dino','native')),
            ('Direct action fit',contrast(direct,'mae','method','dino','native'))],1000)]
    fig,axes=plt.subplots(1,2,figsize=(9,2.85),layout='constrained')
    evidence=[]
    for ax,(title,label,rr,scale) in zip(axes,panels):
        ax.set_title(title,loc='left',weight='bold',fontsize=12)
        ax.axvline(0,color='#4a5255',lw=1,ls='--')
        for i,(name,values) in enumerate(rr):
            center,lo,hi=np.array(values)*scale
            ax.errorbar(center,i,xerr=[[center-lo],[hi-center]],color='#166d73',fmt='o',markersize=5,lw=1.6,capsize=3)
            evidence.append(dict(panel=title,comparison=name,estimate=center,low=lo,high=hi,unit=label))
        ax.set_yticks(range(len(rr)),[s[0] for s in rr])
        ax.set_ylim(len(rr)-.5,-.5);ax.set_xlabel(label,fontsize=9)
        ax.spines[['top','left','right']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.grid(axis='x',alpha=.13)
    fig.suptitle('Clean LIBERO-10 validation · 70 episodes across 10 tasks',fontsize=11,weight='normal')
    dest=HERE/'results'
    for suffix in ('png','pdf'):
        fig.savefig(dest/('localization_and_control.'+suffix),dpi=180,bbox_inches='tight')
    save_csv(dest/'figure_data.csv',evidence)
if __name__=='__main__':main()
