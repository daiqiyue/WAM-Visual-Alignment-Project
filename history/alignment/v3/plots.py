"""Standalone scientific figures from actual saved measurements only."""
from .common import *
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 out=BASE/'figures';out.mkdir(exist_ok=True)
 rows=list(csv.DictReader((ROOT/'training_curves_v3.csv').open()))
 fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
 for mode in sorted({r['mode'] for r in rows}):
  selected=sorted((r for r in rows if r['mode']==mode),key=lambda r:int(r['step']))
  ax=axes[int(mode.startswith('robustwam_'))];ax.plot([int(r['step']) for r in selected],[float(r['validation_action_loss']) for r in selected],marker='o',label=mode.replace('_cosmos',''))
 for ax,title in zip(axes,['Native-memory settings','Added-query settings']):
  ax.set(xlabel='Actual cumulative action updates',ylabel='Held-out action FM loss',title=title);ax.grid(alpha=.25);ax.legend(fontsize=7)
 fig.savefig(out/'heldout_action_loss.png',dpi=160);plt.close(fig)
 path=BASE/'outputs/distillation/seed0/curves.jsonl'
 if path.exists():
  rows=[json.loads(line) for line in path.read_text().splitlines()];fig,axes=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
  for name,ax in zip(['semantic','geometry'],axes):
   ax.plot([r['step'] for r in rows],[r[name+'_future_mse'] for r in rows],marker='.',label='Decoupler, held-out30 generated clips')
   ax.axhline(rows[0][name+'_repeat_current_mse'],linestyle='--',color='gray',label='Repeat current teacher')
   ax.set(xlabel='Distillation updates',ylabel='Future target MSE',title=name.capitalize());ax.grid(alpha=.25);ax.legend(fontsize=8)
  fig.savefig(out/'svam_distillation.png',dpi=160);plt.close(fig)
 # Category rates are a small exposed development subset; never label benchmark.
 path=ROOT/'development_results_v3.csv'
 if path.exists():
  rows=[r for r in csv.DictReader(path.open()) if r['evaluation_status']=='completed' and r['category']=='all' and int(r['completed_episodes'])==10]
  labels=sorted({r['mode']+'/'+r['run_label'] for r in rows})
  if labels:
   fig,ax=plt.subplots(figsize=(max(7,len(labels)*.65),4),constrained_layout=True)
   for suite,shift in [('clean',-.18),('plus',.18)]:
    values=[next((float(r['success_rate'])*100 for r in rows if r['mode']+'/'+r['run_label']==label and r['suite']==suite),np.nan) for label in labels]
    ax.bar(np.arange(len(labels))+shift,values,width=.36,label=suite)
   ax.set(xticks=np.arange(len(labels)),xticklabels=labels,ylim=(0,105),ylabel='Success (%)',title='Exposed development subset:10 clean +10 Plus per checkpoint')
   ax.tick_params(axis='x',labelrotation=65,labelsize=7);ax.legend();fig.savefig(out/'development_success.png',dpi=160);plt.close(fig)
 print('Updated standalone figures from saved measurements')
if __name__=='__main__':main()
