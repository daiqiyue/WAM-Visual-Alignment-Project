import json
import os
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .common import EV,EVALUATION,MODE,read,sha,gate,completed


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    contract=gate();summary=read(EVALUATION/'summary.json');completed(summary['CPU_job'])
    assert summary['new_valid_trials']==40 and summary['reused_valid_trials']==80
    groups=['Clean','OOD','Light','Background','Sensor'];settings=['background_aug','uniform_memory',MODE]
    labels=['Augmentation baseline','Uniform Memory','Sampled-action alignment']
    target=EV/('control_plot_CPU_'+os.environ['SLURM_JOB_ID']);target.mkdir(exist_ok=False)
    fig,ax=plt.subplots(figsize=(9,4.5),constrained_layout=True)
    x=np.arange(len(groups));width=.25
    for index,(setting,label) in enumerate(zip(settings,labels)):
        records=[next(r for r in summary['summary'] if r['setting']==setting and r['group']==group) for group in groups]
        bars=ax.bar(x+(index-1)*width,[100*r['rate'] for r in records],width,label=label)
        ax.bar_label(bars,labels=[f"{r['successes']}/{r['trials']}" for r in records],padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=groups,ylabel='Task success (%)',ylim=(0,117),yticks=[0,20,40,60,80,100])
    ax.legend(fontsize=8,loc='upper right');ax.spines[['top','right']].set_visible(False)
    ax.set_title('Fixed exposed development cases, seed0, 5,000 updates')
    fig.text(.5,.002,'40 shared cases / 10 task-init groups. Historical controls reused; OOD is a LIBERO-Plus visual subset.',ha='center',fontsize=8)
    for suffix in ['png','pdf']:fig.savefig(target/('success_rates.'+suffix),dpi=180)
    plt.close(fig)
    result=dict(state='completed_CPU_plot_AI_review_pending',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),source_contract_sha256=contract['identity_sha256'],
        summary_sha256=sha(EVALUATION/'summary.json'),figure=str(target/'success_rates.png'),
        actual_AI_views=0,human_reviews=0,formal_or_reserved=False,goal_achieved=False)
    with (target/'manifest.json').open('x') as f:json.dump(result,f,indent=2)
    print(result,flush=True)


if __name__=='__main__':main()
