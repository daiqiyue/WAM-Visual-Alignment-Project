"""Read actual recorded points only; no model loading, interpolation or selection."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v25.decay1x.common import ROOT,HERE as BASE,read,sha
from v25.decay1x.evaluation.common import admitted_model
from .gate import source_gate
import os

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def main():
    p=argparse.ArgumentParser();p.add_argument('--label',required=True);args=p.parse_args()
    assert '/' not in args.label
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    source_gate();admitted_model()
    new=BASE/'outputs/decay5000_attempt0/domain_adversarial_decay/seed0'
    directories=[ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0',
                 ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0',
                 ROOT/'alignment/v25/outputs/adversarial5000_attempt0/domain_adversarial/seed0',new]
    names=['Augmentation baseline','Uniform Memory','DANN fixed0.1','DANN inverse-decay']
    validations=[rows(path/'validation_curve.jsonl') for path in directories]
    training=rows(new/'updates.jsonl')
    target=EV/args.label;target.mkdir(exist_ok=False)
    fig,axes=plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    fields=['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss']
    titles=['Clean action FM','Background action FM','Official optical action FM','Video FM (valid future windows)']
    for ax,field,title in zip(axes.flat,fields,titles):
        for label,recorded in zip(names,validations):
            points=[r for r in recorded if r.get(field) is not None]
            if points:ax.plot([r['step'] for r in points],[r[field] for r in points],marker='o',markersize=3,label=label)
        ax.set(xlabel='Retained optimizer updates',ylabel='Fixed validation loss',title=title);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Recorded validation points;20 windows/10 held-out episodes. Lines only connect measured points.')
    for suffix in ['png','pdf']:fig.savefig(target/f'validation_common.{suffix}',dpi=180)
    plt.close(fig)
    if training:
        fig,axes=plt.subplots(3,1,figsize=(10,8),constrained_layout=True)
        for ax,field,title in zip(axes,['action_loss','domain_loss','adversarial_coefficient'],
             ['Native action FM (stochastic training windows)','Domain classifier cross entropy (not an OOD score)','Scheduled feature gradient-reversal coefficient']):
            values=[r[field] for r in training];steps=[r['step'] for r in training]
            ax.plot(steps,values,lw=.5,alpha=.7,label='All recorded raw points')
            if len(values)>=50 and field!='adversarial_coefficient':
                ax.plot(steps[49:],np.convolve(values,np.ones(50)/50,mode='valid'),lw=1.5,label='Trailing50 mean, supplementary')
            ax.set(xlabel='Retained optimizer updates',title=title);ax.grid(alpha=.2);ax.legend(fontsize=8)
        for suffix in ['png','pdf']:fig.savefig(target/f'training_raw.{suffix}',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
    for domain in ['photometric','background','official_optical']:
        points=[r for r in validations[-1] if 'domain_clean_CE' in r]
        if points:
            x=[r['step'] for r in points]
            ce=[(r['domain_clean_CE']+r['domain_'+domain+'_CE'])/2 for r in points]
            acc=[(r['domain_clean_accuracy']+r['domain_'+domain+'_accuracy'])/2 for r in points]
            axes[0].plot(x,ce,'o-',label=domain);axes[1].plot(x,acc,'o-',label=domain)
    axes[0].axhline(np.log(2),ls='--',color='grey',label='Zero-logit reference')
    axes[1].axhline(.5,ls='--',color='grey',label='Balanced random reference')
    for ax,title in zip(axes,['Balanced held-out domain CE','Balanced held-out domain accuracy']):
        ax.set(xlabel='Retained optimizer updates',title=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
    axes[1].set_ylim(-.02,1.02)
    for suffix in ['png','pdf']:fig.savefig(target/f'domain_validation.{suffix}',dpi=180)
    plt.close(fig)
    inputs={str(d/n):sha(d/n) for d in directories for n in ['validation_curve.jsonl'] if (d/n).exists()}
    if (new/'updates.jsonl').exists():inputs[str(new/'updates.jsonl')]=sha(new/'updates.jsonl')
    result=dict(state='completed_CPU_plot_of_actual_recorded_prefix',checked_UTC=datetime.now(timezone.utc).isoformat(),
        source_code_sha256=sha(Path(__file__)),inputs_sha256=inputs,new_logged_updates=len(training),
        measured_validation_steps={n:[r['step'] for r in v] for n,v in zip(names,validations)},
        interpolation=False,generated_or_missing_measurements=False,full_training_completed=bool((BASE/'evidence/full_admission.json').exists()),
        new_control_result='unavailable here; see strict evaluation admission',goal_achieved=False)
    (target/'recorded_points.json').write_text(json.dumps(dict(validation=dict(zip(names,validations)),training=training),indent=2)+'\n')
    (target/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    smoke_seconds=read(BASE/'evidence/smoke_admission.json')['GPU_allocation_seconds']
    text=['# v25 inverse-decay recorded learning progress','',f"Actually logged retained updates: {len(training)} of5000.",
          'Measured validation steps: '+json.dumps(result['measured_validation_steps']),
          '', 'All raw training points are retained. Trailing50 means, where available, are supplementary. Straight segments connect actual validation points; no additional measurements are inferred.',
          'Action/video FM are comparable on the shared fixed inputs. Memory MSE and domainCE are different objectives and are not ranked against each other.',
          'The domain classifier predicts source clean/augmentation labels on pooled actual policy memories; eight depth readouts are correlated, not eight demonstrations. Accuracy near chance or lower domain separation does not establish robustness or adequate classifier training.',
          'Fixed20 validation windows cover10 held-out episodes; the complete episode-level validation split remains71, disjoint from308 training episodes. No v3 final or reserved140 data is used.',
          'Full control success rates are unavailable until the separate strict rollout report. Training adequacy requires the actual late measured points, not the training trace alone; this report does not choose another checkpoint.',
          '', f'Actual smoke allocated{smoke_seconds} GPU seconds; proof: {BASE / "evidence/smoke_admission.json"}. Full run costs are separate.']
    (target/'learning_progress.md').write_text('\n'.join(text)+'\n')
    print(result)

if __name__=='__main__':main()
