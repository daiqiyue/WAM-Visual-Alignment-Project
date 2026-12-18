"""Read-only predeclared512-window-fit review, separate from full-data validation."""
from pathlib import Path
import csv
import json
import os
import subprocess
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v44_qualification')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT,SHARED,digest,now,sha,write
from v34 import safe_storage
from v44.restore_contract_v2 import location

BASE=Path(__file__).resolve().parent
OUTPUT=SHARED/'assets/cosmos_visual_alignment/v44_temporal_delta/qualification_curve_v1'


def main():
    plan=json.loads((BASE/'qualification_curve_plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    folder=location('delta','smallfit512')
    status=json.loads((folder/'status.json').read_text())
    if status['status']!='completed':
        write(BASE/'qualification_curve_failure.json',dict(status='not_run',utc=now(),reason='Source512jobdidnotcomplete',source_status=status,
            no_new_training_or_rollout=True));return
    assert status['updates_completed']==512
    rows=[json.loads(line) for line in (folder/'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(1,513))
    protocol=json.loads((folder/'protocol.json').read_text())
    assert len(protocol['small_fit_train_specs'])==4 and len(protocol['validation_indices'])==20
    points={kind:[] for kind in ['train_probe','validation']}
    for kind in points:
        for step in [0,256,512]:
            p=folder/f'{kind}_{step:05d}.json';v=json.loads(p.read_text())
            assert v['windows']==(4 if kind=='train_probe' else 20)
            points[kind].append(dict(step=step,**{k:x for k,x in v.items() if k!='samples'}))
    null=points['train_probe'][-1]['mean_zero_change_loss'];delta=points['train_probe'][-1]['mean_delta_loss']
    raw=subprocess.check_output(['sacct','-j',str(status['job_id']),'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    primary=next(line.split('|') for line in raw.splitlines() if line.split('|')[0]==str(status['job_id']))
    assert primary[1:3]==['COMPLETED','0:0']
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000)
    OUTPUT.mkdir(parents=True,exist_ok=False);(BASE/'qualification_curves').symlink_to(OUTPUT,target_is_directory=True)
    columns=['step','sample','task_index','episode_index','action_loss','video_loss','alignment_loss','delta_loss','zero_change_loss','delta_weight']
    with (OUTPUT/'raw_train.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=columns);w.writeheader();w.writerows({k:r[k] for k in columns} for r in rows)
    fig,axes=plt.subplots(2,4,figsize=(14,6.5),layout='constrained')
    for ax,field,title in zip(axes[0],['action_loss','video_loss','alignment_loss','delta_loss'],['ActionFM','VideoFM','Theia patchcosine loss','Normalizedtemporal differenceMSE']):
        valid=[r for r in rows if r[field] is not None]
        ax.plot([r['step'] for r in valid],[r[field] for r in valid],alpha=.25,lw=.6,color='#2563eb')
        if len(valid)>=20:ax.plot([r['step'] for r in valid][19:],np.convolve([r[field] for r in valid],np.ones(20)/20,mode='valid'),lw=1,color='#2563eb')
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Loss')
        if field=='delta_loss':ax.plot([r['step'] for r in rows],[r['zero_change_loss'] for r in rows],'--',color='#64748b',lw=.8);ax.set_yscale('symlog',linthresh=1)
    for ax,field,title in zip(axes[1,:3],['mean_action_loss','mean_alignment_loss','mean_delta_loss'],['Action measuredprobes','Patch measuredprobes','Temporal measuredprobes']):
        for kind,label,color in [('train_probe','Four trainwindows','#2563eb'),('validation','20 held-outwindows','#d97706')]:
            ax.plot([p['step'] for p in points[kind]],[p[field] for p in points[kind]],'o-',ms=3,color=color,label=label)
            if field=='mean_delta_loss':ax.plot([p['step'] for p in points[kind]],[p['mean_zero_change_loss'] for p in points[kind]],'--',lw=.8,color=color)
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Loss');ax.legend(fontsize=7)
    axes[1,3].axis('off');axes[1,3].text(.03,.95,'Independent C0 small-fit qualification\n4 trainwindows repeated512times\n20 validationwindows /10episodes\nNoise repeats are not new demonstrations\nRaw512points retained\nNo measured cosine readout\nNo control or convergence claim',va='top',fontsize=9)
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Theia temporal-difference qualification · actual512updates · notfull-data training',fontsize=11)
    for extension in ['png','pdf']:fig.savefig(OUTPUT/('curves.'+extension),dpi=160)
    plt.close(fig)
    summary=dict(status='completed',utc=now(),source_job=status['job_id'],allocated_GPU_seconds=int(primary[3]),
        plan_sha256=plan['identity_sha256'],execution_plan_sha256=plan['execution_plan_sha256'],
        optimizer_updates=512,train_distinct_windows=len({r['sample'] for r in rows}),
        train_distinct_episodes=len({r['episode_index'] for r in rows}),measured_points=points,
        final_train_delta_below_measured_null=delta<null,delta_validation_cosine='unavailable',
        plateau='unavailable; only3probe points in a smallfit qualification',new_rollouts=0,
        interpretation='Fit and held-outtarget progress only. Full142-window validation is a different scope. Formal qualification/deployment remain separate gates.')
    write(OUTPUT/'summary.json',summary)
    write(BASE/'qualification_curves_completed.json',dict(status='completed',utc=now(),result=str(OUTPUT/'summary.json'),result_sha256=sha(OUTPUT/'summary.json'),source_job=status['job_id'],AI_visual_review='notyetperformed'))


if __name__=='__main__':main()
