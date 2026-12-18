"""Existing measurements only; moving and fixed reference errors stay distinct."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v20.retry1.training_common import ROOT,HERE as BASE,MODE,load_plan,read,sha,digest

HERE=Path(__file__).resolve().parent


def csv_file(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    parser=argparse.ArgumentParser();parser.add_argument('--through',type=int,choices=[1000,2500,5000],required=True);args=parser.parse_args()
    plan=load_plan();manifest=read(HERE/'source_manifest.json')
    assert digest({k:v for k,v in manifest.items() if k!='identity_sha256'})==manifest['identity_sha256']
    assert manifest['training_plan_sha256']==plan['identity_sha256']
    for name,expected in manifest['sources'].items():assert sha(ROOT/name)==expected,name
    if args.through==5000:
        proof=read(BASE/f'full_{MODE}_admission.json');assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256']
    dest=HERE/f'progress{args.through}_CPU_{os.environ["SLURM_JOB_ID"]}';dest.mkdir(exist_ok=False)
    settings=[('Moving clean target',ROOT/'alignment/v16/outputs/native5000_attempt0'/MODE/'seed0'),('Fixed C0 target',BASE/'outputs'/plan['labels']['full']/MODE/'seed0')]
    steps=[s for s in plan['validation_steps']['full'] if s<=args.through]
    common=['mean_action_loss','mean_official_optical_action_loss','mean_background_action_loss','mean_video_loss','mean_alignment_loss']
    fields=['clean_action_loss','augmented_action_loss','video_loss','alignment_loss','grad_norm']
    raw=[];bins=[];values=[];fixed=[];coverage=[];hashes={};samples=None
    for label,directory in settings:
        updates=[json.loads(line) for line in (directory/'updates.jsonl').read_text().splitlines()[:args.through]]
        assert len(updates)==args.through and [r['sample'] for r in updates]==plan['training_sequence'][:args.through]
        for row in updates:raw.append(dict(setting=label,step=row['step'],sample=row['sample'],training_memory_target='own clean' if label==settings[0][0] else 'fixed C0',**{k:row.get(k) for k in fields}))
        for start in range(0,args.through,100):
            part=updates[start:start+100];b=dict(setting=label,step=part[-1]['step'],measurements=len(part))
            for field in fields:
                observed=[r[field] for r in part if r.get(field) is not None];b[field]=float(np.mean(observed)) if observed else None
            bins.append(b)
        coverage.append(dict(setting=label,optimizer_updates=args.through,episodes=len({r['episode_index'] for r in updates}),unique_windows=len({r['sample'] for r in updates}),clipped_norm_gt1=sum(r['grad_norm']>1 for r in updates),video_updates=sum(r['video_loss'] is not None for r in updates)))
        for step in steps:
            path=directory/f'validation_{step:05d}.json';v=read(path);keys=[r['sample'] for r in v['samples']]
            if samples is None:samples=keys
            assert keys==samples and v['windows']==20 and v['episodes']==10;hashes[str(path)]=sha(path)
            values.append(dict(setting=label,step=step,**{field:v[field] for field in common}))
            if label==settings[1][0]:fixed.append(dict(setting=label,step=step,value=v['mean_fixed_C0_official_optical_memory_error'],source='actual new validation',windows=20,readers=8))
    diag=read(ROOT/'alignment/v17/diagnostics/feature_drift/summary.json');assert diag['every_original_scalar_exact'] and diag['matched_original_scalar_checks']==240
    for row in diag['summary']:
        if row['model']==MODE and row['branch']=='official_optical' and row['region']=='all' and row['step']<=args.through:
            fixed.append(dict(setting=settings[0][0],step=row['step'],value=row['C0_clean_relative_MSE'],source='reused actual read-only v17 diagnosis',windows=20,readers=8))
    for name,rows in [('training_raw.csv',raw),('training_100_update_bins.csv',bins),('validation_common_actual.csv',values),('fixed_C0_reference_actual.csv',fixed)]:csv_file(dest/name,rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    storage=read(ROOT/'alignment/v6/storage.json');figures=Path(storage['assets_root'])/f'figures/v20_fixed_C0_target/learning{args.through}_CPU_{os.environ["SLURM_JOB_ID"]}';figures.mkdir(parents=True,exist_ok=False)
    colors=['#d99b3f','#4a8c9b'];fig,axes=plt.subplots(2,3,figsize=(12,7))
    titles=['Clean action FM','Official optical action FM','Background action FM','Video FM','OWN-clean memory relative MSE']
    for axis,field,title in zip(axes.flat,common,titles):
        for (label,_),color in zip(settings,colors):
            rows=[r for r in values if r['setting']==label];axis.plot([r['step'] for r in rows],[r[field] for r in rows],'o-',color=color,label=label,markersize=4)
        axis.set_title(title);axis.set_xlabel('Optimizer updates');axis.grid(alpha=.15)
    axis=axes.flat[5]
    for (label,_),color in zip(settings,colors):
        rows=sorted([r for r in fixed if r['setting']==label],key=lambda r:r['step']);axis.plot([r['step'] for r in rows],[r['value'] for r in rows],'o-',color=color,label=label,markersize=4)
    axis.set_title('FIXED-C0 optical memory relative MSE');axis.set_xlabel('Optimizer updates');axis.grid(alpha=.15)
    axes.flat[0].legend(frameon=False,fontsize=9);fig.suptitle('Actual fixed20 validation windows /10 episodes; baseline C0 diagnostics only0/1k/5k')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figures/f'validation_losses.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for axis,field,title in zip(axes.flat,['clean_action_loss','video_loss','alignment_loss','grad_norm'],['Clean action FM','Video FM','Training memory loss (DIFFERENT targets)','Global norm before clipping']):
        for (label,_),color in zip(settings,colors):
            observed=[r for r in raw if r['setting']==label and r[field] is not None];means=[r for r in bins if r['setting']==label and r[field] is not None]
            axis.scatter([r['step'] for r in observed],[r[field] for r in observed],s=2,alpha=.05,color=color,rasterized=True)
            axis.plot([r['step'] for r in means],[r[field] for r in means],label=label,color=color)
        if field in ['clean_action_loss','grad_norm']:axis.set_yscale('log')
        if field=='grad_norm':axis.axhline(1,color='black',linestyle=':',linewidth=1)
        axis.set_title(title);axis.set_xlabel('Optimizer updates');axis.grid(alpha=.15)
    axes.flat[0].legend(frameon=False,fontsize=9);fig.suptitle('All raw points +100-update means; training target errors are not a quality ranking');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figures/f'training_losses.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    result=dict(status='completed_CPU_existing_progress_curves',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),through=args.through,training_plan_sha256=plan['identity_sha256'],analysis_manifest_sha256=manifest['identity_sha256'],raw_training_rows=len(raw),new_updates=args.through,reused_updates=args.through,actual_common_validation_steps=steps,validation_windows=20,validation_episodes=10,coverage=coverage,last_common_values=[r for r in values if r['step']==args.through],fixed_C0_actual_points=fixed,validation_files_sha256=hashes,figures=str(figures),AI_image_review='pending actual inspection',human_reviews=0,new_GPU_jobs=0,new_validation_computation=0,new_rollouts=0,limits='Common own-clean and fixed-C0 errors are distinct. Old C0 reference metric only three actual diagnostic points, others unavailable; repeated readers/noises are not new demonstrations. Loss decline does not establish convergence/control benefit. Fixed5000 selection unchanged.')
    with (dest/'summary.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='validation_files_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
