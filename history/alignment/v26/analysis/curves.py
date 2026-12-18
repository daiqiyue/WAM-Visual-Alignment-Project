"""Measured covariance and common learning curves; no inferred or selected points."""
import argparse
import json
import os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v26.common import ROOT,HERE as BASE,read,sha
from v26.evaluation.revision2.common import admitted_model
from .gate import source_gate,EV


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_validation(target,names,validations):
    fig,axes=plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    fields=['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss']
    titles=['Clean action FM','Background action FM','Official optical action FM','Video FM (valid future windows)']
    for ax,field,title in zip(axes.flat,fields,titles):
        for label,recorded in zip(names,validations):
            points=[r for r in recorded if r.get(field) is not None]
            ax.plot([r['step'] for r in points],[r[field] for r in points],marker='o',markersize=3,label=label)
        ax.set(xlabel='Retained optimizer updates',ylabel='Fixed validation loss',title=title);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Measured validation points:20 windows/10 held-out episodes. Lines connect observations only.')
    for suffix in ['png','pdf']:fig.savefig(target/f'validation_common.{suffix}',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);args=parser.parse_args()
    assert '/' not in args.label and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    contract=source_gate();model=admitted_model()
    new=Path(model['checkpoint']).parent
    directories=[ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0',
                 ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0',new]
    names=['Augmentation baseline','Uniform Memory','Relative covariance']
    validations=[rows(d/'validation_curve.jsonl') for d in directories]
    training=rows(new/'updates.jsonl')
    assert [r['step'] for r in training]==list(range(1,5001))
    assert validations[-1][-1]['step']==5000
    target=EV/args.label;target.mkdir(exist_ok=False)
    plot_validation(target,names,validations)
    fig,axes=plt.subplots(4,1,figsize=(10,10),constrained_layout=True)
    for ax,field,title in zip(axes,['action_loss','covariance_loss','video_loss','clean_covariance_energy'],
            ['Native action FM','Relative covariance objective (unweighted)',
             'Video FM (only valid future windows)','Detached clean covariance energy (not a target accuracy)']):
        points=[r for r in training if r.get(field) is not None]
        values=[r[field] for r in points];steps=[r['step'] for r in points]
        ax.plot(steps,values,lw=.5,alpha=.6,label='Every recorded raw point')
        if len(values)>=50:
            ax.plot(steps[49:],np.convolve(values,np.ones(50)/50,mode='valid'),lw=1.4,label='Trailing50 available observations, supplementary')
        ax.set(xlabel='Retained optimizer updates',title=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
    for suffix in ['png','pdf']:fig.savefig(target/f'training_raw.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
    for domain in ['photometric','background','official_optical']:
        field='mean_'+domain+'_covariance_loss'
        points=[r for r in validations[-1] if r.get(field) is not None]
        axes[0].plot([r['step'] for r in points],[r[field] for r in points],'o-',label=domain)
    energy=[r for r in validations[-1] if r.get('mean_clean_covariance_energy') is not None]
    axes[1].plot([r['step'] for r in energy],[r['mean_clean_covariance_energy'] for r in energy],'o-',label='Clean covariance energy')
    for ax,title in zip(axes,['Held-out relative covariance loss','Clean covariance target energy']):
        ax.set(xlabel='Retained optimizer updates',title=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
    for suffix in ['png','pdf']:fig.savefig(target/f'covariance_validation.{suffix}',dpi=180)
    plt.close(fig)
    inputs={str(d/'validation_curve.jsonl'):sha(d/'validation_curve.jsonl') for d in directories}
    inputs[str(new/'updates.jsonl')]=sha(new/'updates.jsonl')
    # Describe measured late changes without declaring convergence or causality.
    last={}
    for field in ['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss',
                  'mean_video_loss','mean_background_covariance_loss','mean_official_optical_covariance_loss',
                  'mean_clean_covariance_energy']:
        points=[r for r in validations[-1] if r['step'] in [3500,5000] and r.get(field) is not None]
        if len(points)==2:
            a,b=points;last[field]=dict(step3500=a[field],step5000=b[field],
                percent_change=100*(b[field]/a[field]-1) if a[field] else None)
    result=dict(state='completed_CPU_curves_fixed5000',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),source_contract_sha256=contract['identity_sha256'],
        checkpoint_sha256=model['sha256'],inputs_sha256=inputs,new_logged_updates=len(training),
        measured_validation_steps={n:[r['step'] for r in v] for n,v in zip(names,validations)},
        measured_late_changes=last,interpolation=False,new_measurements=False,
        windows=20,validation_episodes=10,complete_episode_validation_split=71,
        success_rate=None,formal_or_reserved=False,goal_achieved=False)
    with (target/'recorded_points.json').open('x') as f:json.dump(dict(validation=dict(zip(names,validations)),training=training),f,indent=2)
    with (target/'manifest.json').open('x') as f:json.dump(result,f,indent=2)
    report=['# v26 measured learning progress','',
        'All5000 raw update records and all measured validation points are retained. Smoothing only supplements raw points; validation lines only connect observations.',
        'The relative covariance objective is normalized Frobenius error of centered clean/augmented channel covariances. Memory MSE is a different descriptive metric and is not the v26 training objective.',
        'Clean covariance energy is monitored to expose possible scale changes; neither lower discrepancy nor energy alone establishes useful invariant representation or OOD control improvement.',
        'The20-window curves are kept separate from the fixed142-window/71-episode endpoint. Paired clean/augmented views and784 tokens do not increase the number of independent demonstrations.',
        'The5000 endpoint was fixed before results. No earlier checkpoint is chosen using these curves or development success rates.',
        '', 'Measured late3500 to5000 changes:', '',json.dumps(last,indent=2),
        '', 'Training adequacy and OOD benefit remain distinct. See strict native40 report for actual success counts. No formal/reserved cases are used.']
    with (target/'learning_progress.md').open('x') as f:f.write('\n\n'.join(report)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
