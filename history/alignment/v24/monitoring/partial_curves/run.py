"""Preserve all complete prefix rows; never interpolate missing validations."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v24.common import HERE as BASE, ROOT, read, sha

HERE=Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan=read(HERE/'plan.json')
    for path,expected in plan['sources_sha256'].items():assert sha(ROOT/path)==expected,path
    job=os.environ['SLURM_JOB_ID'];T=read(BASE/'plan.json')
    assert T['identity_sha256']==plan['training_plan_sha256']
    out=BASE/'outputs'/T['labels']['full']/'native_official_memory/seed0'
    raw=(out/'updates.jsonl').read_bytes();lines=raw.splitlines()
    if not raw.endswith(b'\n'):lines=lines[:-1]
    rows=[json.loads(line) for line in lines];n=len(rows)
    assert 0<n<5000 and [r['step'] for r in rows]==list(range(1,n+1))
    snapshot=b'\n'.join(lines)+b'\n'
    rawval=(out/'validation_curve.jsonl').read_bytes();vals=rawval.splitlines()
    if not rawval.endswith(b'\n'):vals=vals[:-1]
    measured=[json.loads(line) for line in vals]
    assert measured and max(r['step'] for r in measured)<=n
    steps=[r['step'] for r in measured]
    assert steps==T['validation_steps']['full'][:len(steps)]
    models={}
    for mode,label in [('native_official_aug','Background augmentation'),('native_official_memory','Uniform Memory')]:
        source=ROOT/'alignment/v21/outputs/optical_background5000_attempt0'/mode/'seed0/validation_curve.jsonl'
        models[label]=[json.loads(x) for x in source.read_text().splitlines() if json.loads(x)['step'] in steps]
        assert [r['step'] for r in models[label]]==steps
    models['Velocity + Memory']=measured
    report=BASE/'monitoring'/f'partial_curves_CPU_{job}';report.mkdir(exist_ok=False)
    figures=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v24_matched_velocity_consistency'/f'partial_curves_CPU_{job}'
    figures.mkdir(parents=True,exist_ok=False)
    (report/'training_prefix.jsonl').write_bytes(snapshot)
    (report/'validation_prefix.jsonl').write_bytes(b'\n'.join(vals)+b'\n')
    (report/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    def write_csv(name,values):
        keys=list(dict.fromkeys(k for r in values for k in r))
        with (report/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,keys);writer.writeheader();writer.writerows(values)
    fields=['step','sample','action_loss','alignment_loss','velocity_consistency_loss','weighted_velocity_loss',
            'video_loss','grad_norm','seconds','peak_allocated_bytes']
    write_csv('training_all_raw.csv',[{k:r.get(k) for k in fields} for r in rows])
    write_csv('validation_matched_raw.csv',[dict(setting=label,**r) for label,values in models.items() for r in values])
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    paths=[]
    def save(fig,name):
        for suffix in ['png','pdf']:
            path=figures/f'{name}.{suffix}';fig.savefig(path,dpi=180,bbox_inches='tight');paths.append(str(path))
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    common=[('mean_action_loss','Clean action FM'),('mean_background_action_loss','Background action FM'),
            ('mean_official_optical_action_loss','Official optical action FM'),('mean_video_loss','Original video FM')]
    for ax,(key,title) in zip(axes.flat,common):
        for label,values in models.items():ax.plot(steps,[r[key] for r in values],'o-',markersize=5,label=label)
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Fixed validation loss');ax.grid(alpha=.2)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
    fig.supxlabel(f'{len(steps)} measured points / model; fixed20 windows. Interim results, no convergence or control-benefit claim.',fontsize=9)
    save(fig,'validation_common_raw')
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for ax,(key,title) in zip(axes.flat,[('action_loss','Action FM'),('video_loss','Video FM'),
                             ('alignment_loss','Moving-target Memory MSE'),('velocity_consistency_loss','Moving-target velocity MSE')]):
        y=np.array([r[key] if r[key] is not None else np.nan for r in rows],dtype=float)
        smoothed=[]
        for i in range(n):
            values=y[max(0,i-99):i+1];valid=values[np.isfinite(values)]
            smoothed.append(float(valid.mean()) if len(valid) else np.nan)
        x=np.arange(1,n+1)
        ax.plot(x,y,lw=.5,alpha=.25,label='All raw points');ax.plot(x,smoothed,lw=1.3,label='Mean of up to 100 updates')
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Training loss',yscale='symlog');ax.grid(alpha=.2)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False)
    fig.supxlabel(f'All {n} complete recorded updates; every outlier retained. Smoothing is descriptive only.',fontsize=9)
    save(fig,'training_raw_and_smooth')
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    for key,label in [('photometric','Photometric'),('background','Background'),('official_optical','Official optical')]:
        ax.plot(steps,[r['mean_'+key+'_velocity_consistency'] for r in measured],'o-',label=label)
    ax.set(title='Matched velocity consistency: new model only',xlabel='Optimizer updates',ylabel='Valid-element FP32 MSE')
    ax.legend();ax.grid(alpha=.2)
    fig.supxlabel('Moving clean target; control curves unavailable. Not a measure of task success.',fontsize=9)
    save(fig,'velocity_validation_raw')
    result=dict(state='CPU_partial_figures_generated_AI_inspection_pending',CPU_job=job,
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=T['identity_sha256'],
        raw_training_points=n,raw_validation_steps=steps,
        training_prefix_sha256=hashlib.sha256(snapshot).hexdigest(),report=str(report),figures=paths,
        figure_sha256={p:sha(p) for p in paths},no_interpolated_measurements=True,
        control_points='All matching available new-model steps only, chosen by availability not values',
        future_control_curve_points='Retained unchanged in original complete v21 sources; not drawn at unmatched budgets',
        smoothing='Trailing100 complete rows, first99 use smaller prefixes; NaN video unavailable remains a raw gap',
        human_reviews=0,new_GPU_jobs=0,new_rollouts=0,goal_achieved=False)
    (report/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/f'completed_{job}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='figure_sha256'},indent=2))


if __name__=='__main__':main()
