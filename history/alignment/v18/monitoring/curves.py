"""Fixed-milestone CPU plots; raw measurements and validation windows retained."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path

import numpy as np
from v18.training_common import ROOT,HERE as BASE,load_plan,read,sha,digest

HERE=Path(__file__).resolve().parent
SETTINGS=[('native_official_aug','Augmentation only','v16','native5000_attempt0','#4b6b8a'),
          ('native_official_memory','+ Memory','v16','native5000_attempt0','#df9c39'),
          ('native_theia_current','+ Theia','v18','theia5000_attempt0','#48a48a'),
          ('native_memory_theia_current','+ Memory + Theia','v18','theia5000_attempt0','#ae6aa5')]


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    p=argparse.ArgumentParser();p.add_argument('--milestone',type=int,choices=[1000,2000,3500,5000],required=True);a=p.parse_args()
    plan=load_plan();milestone=a.milestone;directory=HERE/f'actual_{milestone:05d}';assert not directory.exists();directory.mkdir()
    storage=read(ROOT/'alignment/v6/storage.json')
    figures=Path(storage['assets_root'])/'figures/v18_current_theia'/f'actual_{milestone:05d}'
    figures.mkdir(parents=True,exist_ok=False)
    validation_steps=[s for s in plan['validation_steps']['full'] if s<=milestone]
    fields=['step','sample','action_loss','clean_action_loss','augmented_action_loss','video_loss','alignment_loss',
            'grad_norm','alignment_weight','semantic_weight','semantic_loss','clean_semantic_loss','augmented_semantic_loss']
    raw=[];validation=[];sources={};window_reference=None;counts=[]
    for mode,label,version,folder,color in SETTINGS:
        out=ROOT/'alignment'/version/'outputs'/folder/mode/'seed0'
        # Logs may still be growing: copy only the fixed prefix, never hash a changing full file.
        lines=[]
        with (out/'updates.jsonl').open() as f:
            for line in f:
                if len(lines)==milestone:break
                lines.append(json.loads(line))
        assert len(lines)==milestone and [r['step'] for r in lines]==list(range(1,milestone+1))
        assert [r['sample'] for r in lines]==plan['training_sequence'][:milestone]
        assert all(np.isfinite(r['action_loss']) and np.isfinite(r['grad_norm']) for r in lines)
        for r in lines:raw.append(dict(model=mode,training_seed=0,**{k:r.get(k) for k in fields}))
        counts.append(dict(model=mode,updates=milestone,clipped_norm_gt1=sum(r['grad_norm']>1 for r in lines),
                           unique_windows=len({r['sample'] for r in lines}),
                           unique_episodes=len({r['sample'].split(':')[0] for r in lines})))
        for step in validation_steps:
            path=out/f'validation_{step:05d}.json';value=read(path)
            assert value['windows']==20 and value['episodes']==10
            keys=[r['sample'] for r in value['samples']]
            if window_reference is None:window_reference=keys
            assert keys==window_reference
            name=f'{mode}_validation_{step:05d}.json';snapshot=directory/name
            snapshot.write_text(json.dumps(value,indent=2)+'\n');sources[name]=sha(snapshot)
            sources[str(path.relative_to(ROOT))]=sha(path)
            validation.append(dict(model=mode,training_seed=0,step=step,**{k:v for k,v in value.items() if k.startswith('mean_')}))
    csv_write(directory/'training_raw.csv',raw)
    # Old models have no semantic head: unavailable, not zero.
    columns=list(dict.fromkeys(k for r in validation for k in r))
    normalized=[{k:r.get(k) for k in columns} for r in validation];csv_write(directory/'validation_means.csv',normalized)
    sources['training_raw.csv']=sha(directory/'training_raw.csv');sources['validation_means.csv']=sha(directory/'validation_means.csv')
    sources[str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=[('mean_action_loss','Clean action FM'),('mean_official_optical_action_loss','Official optical action FM'),
             ('mean_background_action_loss','Background action FM'),('mean_video_loss','Video FM'),
             ('mean_alignment_loss','Memory relative MSE (unweighted)'),('mean_semantic_loss','Theia 1 - cosine (unweighted)')]
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,(field,title) in zip(axes.flat,metrics):
        for mode,label,_,_,color in SETTINGS:
            part=[r for r in validation if r['model']==mode and r.get(field) is not None]
            if part:ax.plot([r['step'] for r in part],[r[field] for r in part],marker='o',ms=4,color=color,label=label)
        ax.set_title(title,fontsize=11);ax.set_xlabel('Optimizer updates');ax.set_ylabel('Loss')
        ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,frameon=False)
    fig.text(.5,.015,'Seed 0; same fixed 20 validation windows / 10 episodes. Dots are actual measurements. Lines only connect dots; no synthetic points.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.93])
    for extension in ['png','pdf']:fig.savefig(figures/f'validation_losses.{extension}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7));bins=[]
    for ax,(field,title) in zip(axes.flat,[('action_loss','Training action FM (clean / aug mean)'),('video_loss','Training video FM: valid futures'),
                                         ('alignment_loss','Training memory relative MSE'),('semantic_loss','Training Theia 1 - cosine')]):
        for mode,label,_,_,color in SETTINGS:
            part=[r for r in raw if r['model']==mode and r[field] is not None]
            if not part:continue
            x=np.array([r['step'] for r in part]);y=np.array([r[field] for r in part]);assert np.isfinite(y).all()
            ax.scatter(x,y,s=1,alpha=.07,color=color,rasterized=True)
            points=[]
            for start in range(1,milestone+1,100):
                end=min(start+99,milestone);selected=(x>=start)&(x<=end)
                if not selected.any():continue
                mean=float(y[selected].mean());points.append(((start+end)/2,mean))
                bins.append(dict(model=mode,field=field,start=start,end=end,measured_count=int(selected.sum()),mean=mean))
            ax.plot([x for x,y in points],[y for x,y in points],color=color,label=label)
        ax.set_title(title,fontsize=11);ax.set_xlabel('Optimizer updates');ax.set_ylabel('Unweighted loss')
        if field in ['action_loss','video_loss']:ax.set_yscale('log');ax.set_ylabel('Loss (log scale)')
        ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,frameon=False)
    fig.text(.5,.015,'Faint dots: every actual update. Lines: fixed non-overlapping 100-update means. Missing video futures are not zeros.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.93])
    for extension in ['png','pdf']:fig.savefig(figures/f'training_losses.{extension}',dpi=180,bbox_inches='tight')
    plt.close(fig);csv_write(directory/'training_100_update_bins.csv',bins)
    result=dict(status='completed_CPU_fixed_milestone_curves',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                training_plan_sha256=plan['identity_sha256'],milestone=milestone,raw_training_rows=len(raw),validation_steps=validation_steps,
                validation_windows=20,validation_episodes=10,settings=counts,all_validation_window_ids_exact=True,
                sources=sources,figures=str(figures),figure_sha256={str(p):sha(p) for p in sorted(figures.iterdir())},
                interpolated_measurements=0,human_reviews=0,AI_visual_review='pending actual inspection',new_GPU_jobs=0,new_rollouts=0,
                limits='No checkpoint selected. Baselines are old completed runs cropped to equal progress. Semantic metrics unavailable in old models. Different loss definitions cannot be ranked across teachers. Clipping frequency is descriptive, not evidence of reduced effective AdamW learning rate or control harm. Loss progress does not establish control gain or convergence.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['sources','figure_sha256']},indent=2))


if __name__=='__main__':main()
