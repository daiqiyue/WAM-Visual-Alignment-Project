"""Immutable measured milestone snapshot: matched raw training and validation prefixes."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v25.strength3x.common import HERE as BASE,ROOT,read,sha,gate

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,choices=[500,1000,2000,2500,3500,5000],required=True);args=p.parse_args()
    training,old=gate();step=args.step
    out=HERE/'evidence'/f'milestone{step:05d}';out.mkdir(exist_ok=False)
    names=['Augmentation baseline','Uniform Memory','Domain adversarial3x']
    keys=['background_aug','uniform_memory','domain_adversarial_3x']
    directories=[ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0',
        ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0',
        BASE/'outputs/adversarial3x5000_attempt0/domain_adversarial_3x/seed0']
    traces=[];validations=[];provenance=[]
    for key,directory in zip(keys,directories):
        dest=out/'raw'/key;dest.mkdir(parents=True)
        observed=(directory/'updates.jsonl').read_bytes()
        complete=observed[:observed.rfind(b'\n')+1]
        (dest/'updates_observed_complete_lines.jsonl').write_bytes(complete)
        rows=[json.loads(x) for x in complete.splitlines()];assert len(rows)>=step
        prefix=rows[:step];assert [r['step'] for r in prefix]==list(range(1,step+1));traces.append(prefix)
        (dest/f'updates_first{step}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in prefix))
        initial=read(directory/'validation_00000.json');latest=read(directory/f'validation_{step:05d}.json')
        initial_raw=(directory/'validation_00000.json').read_bytes();latest_raw=(directory/f'validation_{step:05d}.json').read_bytes()
        (dest/'validation_00000.json').write_bytes(initial_raw);(dest/f'validation_{step:05d}.json').write_bytes(latest_raw)
        curve=[json.loads(x) for x in (directory/'validation_curve.jsonl').read_text().splitlines()]
        curve=[r for r in curve if r['step']<=step];assert curve[0]['step']==0 and curve[-1]['step']==step
        validations.append(curve)
        (dest/'measured_validation_prefix.json').write_text(json.dumps(curve,indent=2)+'\n')
        provenance.append(dict(setting=key,source_directory=str(directory),observed_complete_rows=len(rows),
            observed_complete_bytes_sha256=hashlib.sha256(complete).hexdigest(),measured_validation_steps=[r['step'] for r in curve],
            initial_validation_sha256=hashlib.sha256(initial_raw).hexdigest(),latest_validation_sha256=hashlib.sha256(latest_raw).hexdigest()))
    for baseline in traces[:2]:
        assert all(a['sample']==b['sample'] and a['augmentation']==b['augmentation'] and (a['video_loss'] is None)==(b['video_loss'] is None)
                   for a,b in zip(traces[-1],baseline))
    for directory in directories[:2]:
        old_initial=read(directory/'validation_00000.json');new_initial=read(directories[-1]/'validation_00000.json')
        assert all(new_initial[k]==old_initial[k] for k in old_initial if k.startswith('mean_'))
        assert [r['sample'] for r in read(directory/f'validation_{step:05d}.json')['samples']]==[r['sample'] for r in read(directories[-1]/f'validation_{step:05d}.json')['samples']]
    new_rows=traces[-1];val=read(directories[-1]/f'validation_{step:05d}.json')
    fields=['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss']
    comparisons=[]
    for key,directory in zip(keys[:2],directories[:2]):
        ref=read(directory/f'validation_{step:05d}.json')
        comparisons.append(dict(reference=key,metrics={f:dict(reference=ref[f],new=val[f],relative_percent=100*(val[f]/ref[f]-1)) for f in fields}))
    plt.rcParams.update({'font.size':9})
    fig,axes=plt.subplots(2,2,figsize=(9,5.6),constrained_layout=True)
    for ax,field,title in zip(axes.flat,fields,['Clean action FM','Background action FM','Official optical action FM','Video FM']):
        for label,records,color in zip(names,validations,['#777777','#E69F00','#0072B2']):
            points=[r for r in records if r.get(field) is not None]
            ax.plot([r['step'] for r in points],[r[field] for r in points],marker='o',markersize=4,label=label,color=color)
        ax.set(xlabel='Retained optimizer updates',ylabel='Fixed validation loss',title=title);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f'Actual validation points through step{step};20 windows/10 held-out episodes')
    for suffix in ['png','pdf']:fig.savefig(out/f'validation_comparison.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,5.6),constrained_layout=True)
    x=[r['step'] for r in new_rows];ce=[r['domain_loss'] for r in new_rows];accuracy=[r['domain_correct']/2 for r in new_rows]
    for ax,values,title in [(axes[0,0],ce,'Training domain CE'),(axes[0,1],accuracy,'Training balanced domain accuracy')]:
        ax.plot(x,values,lw=.5,alpha=.3,label='All raw points')
        if len(x)>=50:ax.plot(x[49:],np.convolve(values,np.ones(50)/50,'valid'),lw=1.5,label='Trailing50 mean')
        ax.set(title=title,xlabel='Retained optimizer updates');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0,0].axhline(np.log(2),color='grey',ls='--',lw=.8);axes[0,1].axhline(.5,color='grey',ls='--',lw=.8)
    axes[0,1].set_ylim(-.02,1.02)
    for domain in ['photometric','background','official_optical']:
        records=validations[-1];xv=[r['step'] for r in records]
        axes[1,0].plot(xv,[(r['domain_clean_CE']+r[f'domain_{domain}_CE'])/2 for r in records],'o-',label=domain)
        axes[1,1].plot(xv,[(r['domain_clean_accuracy']+r[f'domain_{domain}_accuracy'])/2 for r in records],'o-',label=domain)
    axes[1,0].axhline(np.log(2),color='grey',ls='--',lw=.8);axes[1,1].axhline(.5,color='grey',ls='--',lw=.8)
    axes[1,1].set_ylim(-.02,1.02)
    for ax,title in zip(axes[1],['Validation balanced domain CE','Validation balanced domain accuracy']):
        ax.set(title=title,xlabel='Retained optimizer updates');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.suptitle('Domain classifier learning is not a robustness or control-success result')
    for suffix in ['png','pdf']:fig.savefig(out/f'domain_learning.{suffix}',dpi=180)
    plt.close(fig)
    checkpoint=directories[-1]/f'step_{step:05d}_locked.pt'
    proof=dict(passed=True,state='completed_CPU_fixed_milestone_snapshot',checked_UTC=datetime.now(timezone.utc).isoformat(),
        plan_sha256=training['identity_sha256'],retained_updates=step,training_episode_coverage=len({r['episode_index'] for r in new_rows}),
        training_window_coverage=len({r['sample'] for r in new_rows}),all_prefix_samples_augmentation_and_video_availability_match_both_controls=True,
        original20_validation_samples_and_initial_C0_metrics_exact=True,comparisons=comparisons,
        domain_validation_metrics={k:v for k,v in val.items() if k.startswith('domain_')},checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        input_provenance=provenance,source_code_sha256=sha(Path(__file__)),new_closed_loop_rollouts=0,
        causal_control_benefit='unavailable',goal_achieved=False)
    (out/'CPU_admission.json').write_text(json.dumps(proof,indent=2)+'\n')
    lines=[f'# v25 actual step{step} learning snapshot','',
        f"Coverage in retained updates: {proof['training_episode_coverage']}/308 training episodes, {proof['training_window_coverage']}/1987 fixed windows.",
        f'All{step} actual samples/augmentations/video-validity flags match both5000-step controls over the same prefix. Shared initial C0 metrics and actual20 validation sample identities match. No future measurements are filled in.',
        '', 'Validation changes relative to the matched controls (negative is lower FM loss):','',
        '| Reference | Clean action FM | Background action FM | Official optical action FM | Video FM |','|---|---:|---:|---:|---:|']
    for c in comparisons:lines.append('| '+c['reference']+' | '+' | '.join(f"{c['metrics'][f]['relative_percent']:+.2f}%" for f in fields)+' |')
    lines+=['','The domain classifier is trained on clean/augmentation labels, not task success. Domain CE is a different objective from Memory MSE, so their numerical values are not ranked. High domain accuracy means this small readout can distinguish the inputs; low accuracy alone would not certify invariant representations.',
        'Only actual raw points are retained; trailing50 means are supplementary. Validation line segments connect recorded points. No plateau or closed-loop claim follows from this prefix. The independent validation split has71 episodes; these fixed metrics use20 windows from10 episodes.',
        'The two fixed read-only gradient audits at500 and5000 have their own status/evidence and must not be inferred completed from this file.',
        'Current full training and later40-case development evaluation are separate. Reserved140 and v3 final are untouched.']
    (out/'learning_progress.md').write_text('\n'.join(lines)+'\n')
    print({k:v for k,v in proof.items() if k in ['passed','retained_updates','training_episode_coverage','training_window_coverage','comparisons','checkpoint_sha256']})

if __name__=='__main__':main()
