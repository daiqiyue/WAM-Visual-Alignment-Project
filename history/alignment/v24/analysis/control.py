"""Simple English plots from strict actual120-row results, no new statistics or scoring."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from .common import HERE,ROOT,EVAL,ORDER,LABELS,GROUPS,read,sha,actual_control


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan,result=actual_control()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    destination=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v24_matched_velocity_consistency'/f'control_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(parents=True,exist_ok=False)
    colors=['#a5a5a5','#437ba7','#df842e'];rates=result['summary']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,groups in zip(axes,[GROUPS[:2],GROUPS[2:]]):
        x=np.arange(len(groups));width=.24
        for i,(setting,label,color) in enumerate(zip(ORDER,LABELS,colors)):
            values=[100*next(r['rate'] for r in rates if r['setting']==setting and r['group']==g) for g in groups]
            bars=ax.bar(x+(i-1)*width,values,width,color=color,label=label)
            ax.bar_label(bars,labels=[f'{v:.1f}%' for v in values],padding=3,fontsize=8)
        ax.set_xticks(x,groups);ax.set_ylim(0,115);ax.set_ylabel('Success rate (%)')
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncols=3,frameon=False,fontsize=9)
    fig.supxlabel('Seed0, fixed5,000 updates; exposed development only. Clean n=10, OOD n=30, each visual category n=10.',fontsize=9)
    for suffix in ['png','pdf']:fig.savefig(destination/f'success_rates.{suffix}',dpi=180)
    plt.close(fig)
    rows=list(csv.DictReader((EVAL/'by_case.csv').open()));lookup={(r['setting'],r['case_id']):r for r in rows}
    assert len(lookup)==len(rows)==120
    matrix=np.array([[lookup[s,c['case_id']]['success']=='True' for s in ORDER] for c in plan['cases']],dtype=np.int8)
    fig,ax=plt.subplots(figsize=(9,13),layout='constrained');ax.imshow(matrix,aspect='auto',cmap=ListedColormap(['#c66c6c','#5c9879']),vmin=0,vmax=1)
    ax.set_xticks(range(3),['BG augmentation','Uniform Memory','Velocity + Memory']);ax.xaxis.tick_top()
    ax.set_yticks(range(40),[f'T{c["task_index"]:02d} {c["category"]} / {c["case_id"]}' for c in plan['cases']],fontsize=7)
    for i in range(40):
        for j in range(3):ax.text(j,i,'S' if matrix[i,j] else 'F',ha='center',va='center',fontsize=8,color='white')
    ax.set_title('All40 paired cases; S = success, F = failure',pad=25)
    for suffix in ['png','pdf']:fig.savefig(destination/f'all_case_outcomes.{suffix}',dpi=180)
    plt.close(fig)
    proof=dict(state='completed_CPU_control_plots_from_strict120',CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        source_summary_sha256=sha(EVAL/'summary.json'),new_valid_trials=40,reused_valid_trials=80,figures=str(destination),
        statistics='Unchanged predeclared strict report; original raw counts/paired gains/losses retained in evaluation CSVs',
        AI_image_review='pending actual inspection',human_reviews=0,new_GPU_jobs=0,new_rollouts=0,formal_or_reserved=False,goal_achieved=False)
    with (HERE/'control_plots.json').open('x') as f:f.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
