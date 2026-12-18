"""All preregistered formulas/groups after actual CPU admission; no new metrics."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
from v21.common import ROOT,read,sha,checked
from v21.training_common import completed

HERE=Path(__file__).resolve().parent
BASE=HERE.parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['historical','combined'],required=True);args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    presentation=checked(HERE/'plan.json');scientific=checked(BASE/'plan.json')
    assert presentation['gradient_plan_sha256']==scientific['identity_sha256']
    phases=['historical'] if args.phase=='historical' else ['historical','balanced'];aggregate=[];raw=[];sources={}
    for phase in phases:
        directory=BASE/'outputs'/phase/'attempt0';proof=read(directory/'admission.json');assert proof['passed'];completed(proof['CPU_job'])
        for name in ['admission.json','parameter_summary.csv','parameter_gradients.csv']:
            sources[str(directory/name)]=sha(directory/name)
        aggregate+=list(csv.DictReader((directory/'parameter_summary.csv').open()))
        raw+=list(csv.DictReader((directory/'parameter_gradients.csv').open()))
    models=[m['key'] for m in scientific['models'] if args.phase=='combined' or m['key']!='v23_balanced']
    labels={'C0':'C0','v21_aug':'BG Aug','v21_uniform':'Uniform Memory','v22_global':'Global Memory','v23_balanced':'Balanced Memory'}
    forms=['uniform','global','time_balanced'];formlabels=['Uniform formula','Global formula','Time-balanced formula']
    branches=['native_support_surface_background','official_external_optical'];branchlabels=['Procedural background','Official optical']
    groups=['video_LoRA','readers','action_LoRA','shared_representation','all336'];grouplabels=['Video LoRA','Readers','Action LoRA','Shared rep.','All336']
    reference='action_plus_available_video'
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    directory=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v23_time_balanced_weighting'/f'gradient_contract_{args.phase}_CPU_{os.environ["SLURM_JOB_ID"]}'
    directory.mkdir(parents=True,exist_ok=False)
    colors=['#777777','#3479ad','#d97e32'];fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
    for row,(branch,btitle) in enumerate(zip(branches,branchlabels)):
        for j,(form,flabel,color) in enumerate(zip(forms,formlabels,colors)):
            x=np.arange(len(models))+(j-1)*.2
            for k,metric in enumerate(['cosine','auxiliary_to_reference_ratio']):
                values=[]
                for i,model in enumerate(models):
                    part=[r for r in raw if r['model']==model and r['augmentation_branch']==branch and r['formulation']==form and r['reference']==reference and r['parameter_group']=='shared_representation']
                    assert len(part)==10
                    points=[float(r[metric]) for r in part if r[metric]!='']
                    shown=[v for v in points if k==0 or v>0]
                    axes[row,k].scatter(x[i]+np.linspace(-.04,.04,len(shown)),shown,s=8,color=color,alpha=.3)
                    median=np.median(points) if points else np.nan
                    values.append(median if k==0 or median>0 else np.nan)
                axes[row,k].plot(x,values,'o',ms=6,color=color,label=flabel)
        for k in range(2):
            axes[row,k].set_xticks(range(len(models)),[labels[m] for m in models],rotation=15)
            axes[row,k].spines[['top','right']].set_visible(False);axes[row,k].grid(axis='y',alpha=.15)
        axes[row,0].axhline(0,color='black',lw=.7);axes[row,0].set_ylim(-1.05,1.05)
        axes[row,0].set_title(btitle+' / cosine');axes[row,0].set_ylabel('Auxiliary vs main-task gradient cosine')
        axes[row,1].set_yscale('log');axes[row,1].set_title(btitle+' / norm ratio');axes[row,1].set_ylabel('Lambda0.1 auxiliary / main-task norm')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
    fig.supxlabel('Fixed10 windows/branch; dots=available values, large circles=median. Shared rep.=video LoRA+readers.\nUndefined cosine/zero ratios omitted from axes, retained in tables. Untrained formulas are hypothetical, not policy performance.',fontsize=9)
    for suffix in ['png','pdf']:fig.savefig(directory/f'shared_gradients.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    # All5 parameter groups, both branches, both predeclared statistics retained.
    rowkeys=[(m,f) for m in models for f in forms]
    fig,axes=plt.subplots(2,2,figsize=(12,11),layout='constrained')
    cmap=plt.get_cmap('coolwarm').copy();cmap.set_bad('#dddddd')
    for b,(branch,btitle) in enumerate(zip(branches,branchlabels)):
        for k,(metric,title) in enumerate([('median_cosine','Cosine'),('median_auxiliary_to_reference_ratio','Norm ratio (log10 color)')]):
            data=np.full((len(rowkeys),len(groups)),np.nan);text={}
            for i,(model,form) in enumerate(rowkeys):
                for j,group in enumerate(groups):
                    r=next(r for r in aggregate if r['model']==model and r['formulation']==form and r['augmentation_branch']==branch and r['reference']==reference and r['parameter_group']==group)
                    v=float(r[metric]) if r[metric]!='' else None
                    if v is None:text[i,j]='N/A'
                    elif k==0:data[i,j]=v;text[i,j]=f'{v:.2f}'
                    elif v==0:text[i,j]='0'
                    else:data[i,j]=np.log10(v);text[i,j]=f'{v:.1e}'
            ax=axes[b,k];finite=data[np.isfinite(data)]
            norm=Normalize(-1,1) if k==0 else Normalize(float(finite.min())-.1,float(finite.max())+.1)
            im=ax.imshow(data,cmap=cmap,aspect='auto',norm=norm)
            ax.set_xticks(range(5),grouplabels,rotation=20,ha='right',fontsize=8)
            ax.set_yticks(range(len(rowkeys)),[labels[m]+' / '+f.replace('time_balanced','time') for m,f in rowkeys],fontsize=7)
            for (i,j),t in text.items():ax.text(j,i,t,ha='center',va='center',fontsize=6.5,color='black')
            ax.set_title(btitle+' / '+title,fontsize=10);fig.colorbar(im,ax=ax,shrink=.6)
    fig.supxlabel('All fixed model/formula/group combinations. N/A=undefined zero-norm cosine; 0=zero auxiliary norm.\nGradients before clipping/Adam; local diagnostic only. No optimizer updates, new rollouts or inference changes.',fontsize=9)
    for suffix in ['png','pdf']:fig.savefig(directory/f'all_parameter_groups.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    value=dict(state='completed_CPU_all_gradient_formulas_groups_plots',CPU_job=os.environ['SLURM_JOB_ID'],phase=args.phase,
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=presentation['identity_sha256'],gradient_plan_sha256=scientific['identity_sha256'],
        models=models,formulas=forms,groups=groups,source_sha256=sources,figures=str(directory),new_GPU_jobs=0,new_rollouts=0,
        AI_image_review='pending actual inspection',human_reviews=0,formal_or_reserved=False,goal_achieved=False)
    with (HERE/f'{args.phase}_plots.json').open('x') as f:f.write(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value,indent=2))

if __name__=='__main__':main()
