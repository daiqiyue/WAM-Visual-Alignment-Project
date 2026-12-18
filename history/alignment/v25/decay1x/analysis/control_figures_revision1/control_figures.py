"""All fixed groups and all40 pairs, actual CPU-admitted results only."""
import csv
import json
import os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v25.decay1x.common import ROOT,read,sha
from v21.training_common import completed
from v25.decay1x.evaluation.common import EV as SOURCE,source_gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    source_gate();summary=read(SOURCE/'summary.json');completed(summary['CPU_job'])
    pair=read(SOURCE/'coefficient_comparison.json');completed(pair['CPU_job'])
    assert pair['all40_initial_states_inputs_and_RNG_rules_paired'] and pair['decay_summary_sha256']==sha(SOURCE/'summary.json')
    parent=ROOT/'alignment/v25/evaluation/evidence/summary.json';old=read(parent);completed(old['CPU_job'])
    for result in [summary,old]:
        assert result['new_valid_trials']==40 and result['reused_valid_trials']==80
        assert result['all40_pre_action_canonical_guards_passed']
    order=['background_aug','uniform_memory','domain_adversarial','domain_adversarial_decay']
    labels=['Augmentation','Uniform Memory','DANN fixed0.1','DANN decay']
    groups=['Clean','OOD','Light','Background','Sensor']
    rates=[r for r in summary['summary'] if r['setting']!='domain_adversarial']
    rates += [r for r in old['summary'] if r['setting']=='domain_adversarial']
    assert len(rates)==20
    values={(r['setting'],r['group']):r for r in rates};assert len(values)==20
    records=list(csv.DictReader((SOURCE/'by_case.csv').open()))
    records += [r for r in csv.DictReader((parent.parent/'by_case.csv').open()) if r['setting']=='domain_adversarial']
    assert len(records)==160
    for record in records:
        origin=old if record['setting']=='domain_adversarial' else summary
        assert sha(record['metadata'])==origin['metadata_sha256'][record['metadata']]
    destination=Path(__file__).parent/'evidence'/f'control_figures_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(exist_ok=False)
    x=np.arange(5);width=.2
    fig,ax=plt.subplots(figsize=(11,4.6),layout='constrained')
    for i,(key,label,color) in enumerate(zip(order,labels,['#777777','#E69F00','#009E73','#0072B2'])):
        bars=ax.bar(x+(i-1.5)*width,[100*values[key,g]['rate'] for g in groups],width,label=label,color=color)
        ax.bar_label(bars,labels=[f"{100*values[key,g]['rate']:.0f}%" for g in groups],fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=groups,ylim=(0,116),yticks=np.arange(0,101,20),ylabel='Task success (%)',title='Fixed5000 matched-data seed0: exposed development, not final testing')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.02),ncol=4,fontsize=8,frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.text(.5,-.08,'Clean/category:10 cases each; OOD:30. Same starts and RNG rules; later trajectories diverge.',ha='center',va='bottom',fontsize=8)
    for suffix in ['png','pdf']:fig.savefig(destination/f'success_rates.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    cases=sorted(r['case_id'] for r in records if r['setting']=='domain_adversarial_decay');assert len(cases)==40
    by={(r['setting'],r['case_id']):int(r['success']=='True') for r in records}
    matrix=np.array([[by[key,c] for c in cases] for key in order]);assert matrix.shape==(4,40)
    fig,ax=plt.subplots(figsize=(13,2.7),layout='constrained')
    from matplotlib.colors import ListedColormap
    ax.imshow(matrix,aspect='auto',interpolation='nearest',cmap=ListedColormap(['#efb1a8','#78b99a']),vmin=0,vmax=1)
    for i in range(4):
        for j in range(40):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=7)
    ax.set_yticks(range(4),labels=labels);ax.set_xticks(range(40),labels=[c.replace('clean_case','C').replace('plus_case','P') for c in cases],rotation=90,fontsize=7)
    ax.set_title('All40 cases retained:1 success /0 failure. Adaptive development; no selected showcase cases.',fontsize=10)
    for suffix in ['png','pdf']:fig.savefig(destination/f'all40_cases.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    manifest=dict(state='completed_CPU_control_figures_actual_AI_review_pending',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),code_sha256=sha(Path(__file__)),
        source_summary_sha256=sha(SOURCE/'summary.json'),reference_summary_sha256=sha(parent),
        primary_pairing_sha256=sha(SOURCE/'coefficient_comparison.json'),case_count=40,read_only_correlated_records=160,
        rates=rates,selection=False,new_GPU_jobs=0,new_rollouts=0,AI_views=0,human_reviews=0,goal_achieved=False)
    with (destination/'manifest.json').open('x') as f:json.dump(manifest,f,indent=2)
    print(str(destination),flush=True)


if __name__=='__main__':main()
