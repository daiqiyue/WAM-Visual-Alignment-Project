import argparse
import hashlib
import json
import os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v26.analysis.curves import plot_validation
from v13.orchestration.audit import write_csv
from .common import HERE,BASE,ROOT,gate,read,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,required=True);a=p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    plan,training,parent=gate();assert a.step in plan['milestones']
    paths={
        'old_aug':ROOT/'alignment/v21/outputs'/parent['labels']['full']/'native_official_aug/seed0',
        'old_memory':ROOT/'alignment/v21/outputs'/parent['labels']['full']/'native_official_memory/seed0',
        'full_aug':BASE/'outputs'/training['labels']['full']/'native_official_aug/seed0',
        'full_memory':BASE/'outputs'/training['labels']['full']/'native_official_memory/seed0'}
    labels=['LoRA Aug','LoRA Memory','Full action Aug','Full action Memory']
    for path in paths.values():assert (path/f'validation_{a.step:05d}.json').is_file()
    target=HERE/'evidence'/f'milestone{a.step:05d}';target.mkdir(exist_ok=False)
    logs={};hashes={};validations=[];statistics=[]
    for key,path in paths.items():
        text=''.join((path/'updates.jsonl').read_text().splitlines(keepends=True)[:a.step])
        rows=[json.loads(s) for s in text.splitlines()];assert [r['step'] for r in rows]==list(range(1,a.step+1))
        logs[key]=rows;(target/(key+'_retained_prefix.jsonl')).write_text(text)
        hashes[str(path/'updates.jsonl')]=dict(scope='retained immutable prefix only; original may still be appending',
            rows=a.step,sha256=hashlib.sha256(text.encode()).hexdigest())
        points=[]
        for step in [0]+[s for s in training['validation_steps']['full'] if s<=a.step]:
            src=path/f'validation_{step:05d}.json';value=read(src)
            assert value['windows']==20 and value['episodes']==10
            points.append(dict(step=step,**{k:v for k,v in value.items() if k.startswith('mean_')}))
            hashes[str(src)]=sha(src)
        validations.append(points)
        norms=np.array([r['grad_norm'] for r in rows]);coefs=np.minimum(1.,1./(norms+1e-6))
        statistics.append(dict(setting=key,retained_updates=a.step,clipped_updates=int((norms>1).sum()),
            median_global_norm=float(np.median(norms)),max_global_norm=float(norms.max()),
            median_native_coefficient=float(np.median(coefs)),
            actual_training_episodes=len({(r['task_index'],r['episode_index']) for r in rows}),
            unique_training_windows=len({r['sample'] for r in rows})))
    for key,rows in logs.items():
        for x,y in zip(logs['old_aug'],rows):
            assert all(x[k]==y[k] for k in ['step','sample','task_index','episode_index','augmentation']), (key,x['step'])
            assert (x['video_loss'] is None)==(y['video_loss'] is None)
    for key in ('full_aug','full_memory'):
        for index in range(16):
            mode='native_official_aug' if key=='full_aug' else 'native_official_memory'
            reference=BASE/'outputs'/training['labels']['smoke']/mode/'seed0/updates.jsonl'
            row=json.loads(reference.read_text().splitlines()[index])
            assert all(row[k]==logs[key][index][k] for k in ['sample','action_loss','clean_action_loss','augmented_action_loss','alignment_loss','video_loss','grad_norm','augmentation'])
    plot_validation(target,labels,validations)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for label,(key,rows) in zip(labels,logs.items()):
        axes[0].plot([r['step'] for r in rows],[r['grad_norm'] for r in rows],lw=.5,alpha=.7,label=label)
    axes[0].set(yscale='log',xlabel='Retained optimizer updates',ylabel='Native pre-clip global norm',title='Every raw recorded gradient norm')
    axes[0].legend(fontsize=7);axes[0].grid(alpha=.2)
    fractions=[s['clipped_updates']/a.step for s in statistics]
    axes[1].bar(np.arange(4),fractions,color=['#adb5bd','#748ffc','#63b9ae','#d57959'])
    axes[1].set(xticks=np.arange(4),xticklabels=labels,ylim=(0,1.1),ylabel='Fraction of retained updates clipped',title='Same input prefix; different gradient sets')
    axes[1].tick_params(axis='x',labelrotation=20)
    for i,s in enumerate(statistics):axes[1].text(i,fractions[i]+.025,f"{s['clipped_updates']}/{a.step}",ha='center',fontsize=9)
    fig.suptitle('Descriptive optimizer statistics. Coefficients do not establish AdamW effective learning rates.')
    for ext in ('png','pdf'):fig.savefig(target/('gradient_norm_prefix.'+ext),dpi=180)
    plt.close(fig)
    metric_fields=['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss']
    contrasts=[]
    for comparison,control,method in [('alignment_full','full_aug','full_memory'),('freeze_range_aug','old_aug','full_aug'),('freeze_range_memory','old_memory','full_memory')]:
        x=validations[list(paths).index(control)][-1];y=validations[list(paths).index(method)][-1]
        contrasts.append(dict(comparison=comparison,control=control,method=method,step=a.step,
            metrics={field:dict(control=x[field],method=y[field],relative_percent=100*(y[field]/x[field]-1) if x[field] else None) for field in metric_fields}))
    write_csv(target/'clipping_statistics.csv',statistics)
    fields=['step']+metric_fields+['mean_alignment_loss']
    write_csv(target/'validation_points.csv',[dict(setting=k,**{field:r[field] for field in fields}) for k,v in zip(paths,validations) for r in v])
    result=dict(state='completed_CPU_measured_prefix_and_figures_AI_review_pending',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),step=a.step,monitoring_plan_sha256=plan['identity_sha256'],
        all_retained_prefix_inputs_exact=True,both16_smoke_prefixes_exact=True,statistics=statistics,contrasts=contrasts,
        actual_validation_points=validations,source_hashes=hashes,AI_views=0,human_reviews=0,new_GPU_jobs=0,
        new_training_updates=0,new_rollouts=0,new_success_rate=None,goal_achieved=False,
        limits='Partial training,20 fixed windows/10 validation episodes; all71 validation episodes remain held out. No convergence/control claim or checkpoint selection. New full action parameter set changes global clipping; a coefficient is not effective AdamW LR.142-window endpoint is separate.')
    with (target/'manifest.json').open('x') as f:json.dump(result,f,indent=2)
    print({k:v for k,v in result.items() if k not in ('source_hashes','actual_validation_points')},flush=True)


if __name__=='__main__':main()
