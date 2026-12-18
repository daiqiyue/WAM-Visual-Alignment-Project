"""Immutable measured milestone snapshot: matched raw training and validation prefixes."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v26.common import HERE as BASE,ROOT,read,sha,gate

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,choices=[500,1000,2000,2500,3500,5000],required=True);args=p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("SLURM_JOB_ID")
    training,old=gate();step=args.step
    out=HERE/'evidence'/f'milestone{step:05d}';out.mkdir(exist_ok=False)
    names=['Augmentation baseline','Uniform Memory','Relative covariance']
    keys=['background_aug','uniform_memory','covariance_memory']
    directories=[ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0',
        ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0',
        BASE/'outputs/covariance5000_attempt0/covariance_memory/seed0']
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
    for ax,field,title in [(axes[0,0],'covariance_loss','Training relative covariance (unweighted)'),
                          (axes[0,1],'clean_covariance_energy','Training clean covariance energy')]:
        points=[r for r in new_rows if r.get(field) is not None]
        x=[r['step'] for r in points];values=[r[field] for r in points]
        ax.plot(x,values,lw=.5,alpha=.4,label='All raw points')
        if len(x)>=50:ax.plot(x[49:],np.convolve(values,np.ones(50)/50,'valid'),lw=1.5,label='Trailing50 mean')
        ax.set(title=title,xlabel='Retained optimizer updates');ax.grid(alpha=.2);ax.legend(fontsize=7)
    for domain in ['photometric','background','official_optical']:
        records=validations[-1];field='mean_'+domain+'_covariance_loss'
        axes[1,0].plot([r['step'] for r in records],[r[field] for r in records],'o-',label=domain)
    records=validations[-1]
    axes[1,1].plot([r['step'] for r in records],[r['mean_clean_covariance_energy'] for r in records],'o-',label='Clean energy')
    for ax,title in zip(axes[1],['Held-out relative covariance','Held-out clean covariance energy']):
        ax.set(title=title,xlabel='Retained optimizer updates');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.suptitle('Covariance discrepancy and target energy are not control-success results')
    for suffix in ['png','pdf']:fig.savefig(out/f'covariance_learning.{suffix}',dpi=180)
    plt.close(fig)
    pairs=[];counts=[]
    for key,directory in zip(keys[:2],directories[:2]):
        ref=read(directory/f'validation_{step:05d}.json')
        for field in fields:
            name=field[5:];valid=[]
            for a,b in zip(ref['samples'],val['samples']):
                assert a['sample']==b['sample'] and a['task_index']==b['task_index']
                if a[name] is None or b[name] is None:continue
                row=dict(control=key,metric=name,sample=a['sample'],dataset_task_index=a['task_index'],
                         reference=a[name],new=b[name],difference=b[name]-a[name])
                pairs.append(row);valid.append(row)
            episode_differences={}
            for r in valid:episode_differences.setdefault(r['sample'].split(':')[0],[]).append(r['difference'])
            counts.append(dict(control=key,metric=name,windows=len(valid),lower_windows=sum(r['difference']<0 for r in valid),
                episodes=len(episode_differences),lower_episode_means=sum(bool(np.mean(d)<0) for d in episode_differences.values())))
    with (out/'paired_windows.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    checkpoint=directories[-1]/f'step_{step:05d}_locked.pt'
    proof=dict(passed=True,state='completed_CPU_fixed_milestone_snapshot',checked_UTC=datetime.now(timezone.utc).isoformat(),
        plan_sha256=training['identity_sha256'],retained_updates=step,training_episode_coverage=len({(r['task_index'],r['episode_index']) for r in new_rows}),
        training_window_coverage=len({r['sample'] for r in new_rows}),all_prefix_samples_augmentation_and_video_availability_match_both_controls=True,
        original20_validation_samples_and_initial_C0_metrics_exact=True,comparisons=comparisons,
        paired_window_and_episode_counts=counts,
        covariance_validation_metrics={k:v for k,v in val.items() if 'covariance' in k},
        CPU_job=os.environ['SLURM_JOB_ID'],checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        input_provenance=provenance,source_code_sha256=sha(Path(__file__)),new_closed_loop_rollouts=0,
        causal_control_benefit='unavailable',goal_achieved=False)
    (out/'CPU_admission.json').write_text(json.dumps(proof,indent=2)+'\n')
    lines=[f'# v26 actual step{step} learning snapshot','',
        f"Coverage in retained updates: {proof['training_episode_coverage']}/308 training episodes, {proof['training_window_coverage']}/1987 fixed windows.",
        f'All{step} actual samples/augmentations/video-validity flags match both5000-step controls over the same prefix. Shared initial C0 metrics and actual20 validation sample identities match. No future measurements are filled in.',
        '', 'Validation changes relative to the matched controls (negative is lower FM loss):','',
        '| Reference | Clean action FM | Background action FM | Official optical action FM | Video FM |','|---|---:|---:|---:|---:|']
    for c in comparisons:lines.append('| '+c['reference']+' | '+' | '.join(f"{c['metrics'][f]['relative_percent']:+.2f}%" for f in fields)+' |')
    lines+=['','The actual training objective is relative clean/augmentation covariance discrepancy. Original mean_alignment_loss is descriptive pointwise Memory MSE, not the covariance objective. Clean covariance energy changes cannot establish collapse without matched reference measurements; these are not available here.',
        'Only actual raw points are retained; trailing50 means are supplementary. Validation line segments connect recorded points. No plateau or closed-loop claim follows from this prefix. The independent validation split has71 episodes; these fixed metrics use20 windows from10 episodes.',
        'Raw per-window pairs and counts of lower-loss episode means are saved, without treating correlated windows or tokens as independent trials. This report does not choose a checkpoint or change fixed training.',
        'Current full training and later40-case development evaluation are separate. Reserved140 and v3 final are untouched.']
    (out/'learning_progress.md').write_text('\n'.join(lines)+'\n')
    print({k:v for k,v in proof.items() if k in ['passed','retained_updates','training_episode_coverage','training_window_coverage','comparisons','checkpoint_sha256']})

if __name__=='__main__':main()
