import json
import os
from datetime import datetime,timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v26.analysis.curves import plot_validation
from v13.orchestration.audit import write_csv
from .common import EV,ROOT,read,sha,gate,admitted_models,source_gate


def rows(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    contract=gate();training,parent,_=source_gate();models=admitted_models()
    old=ROOT/'alignment/v21/outputs'/parent['labels']['full']
    paths={'old_aug':old/'native_official_aug/seed0','old_memory':old/'native_official_memory/seed0',
        'full_aug':Path(models[0]['checkpoint']).parent,'full_memory':Path(models[1]['checkpoint']).parent}
    names=['LoRA Aug','LoRA Memory','Full action Aug','Full action Memory']
    records={key:rows(p/'updates.jsonl') for key,p in paths.items()};validations=[rows(p/'validation_curve.jsonl') for p in paths.values()]
    for values in records.values():assert [r['step'] for r in values]==list(range(1,5001))
    for key,values in records.items():
        for a,b in zip(records['old_aug'],values):
            assert all(a[k]==b[k] for k in ['step','sample','task_index','episode_index','augmentation']), (key,a['step'])
            assert (a['video_loss'] is None)==(b['video_loss'] is None)
    for p in paths.values():
        final=read(p/'validation_05000.json');assert final['windows']==20 and final['episodes']==10
        ref=read(paths['old_aug']/'validation_05000.json')
        assert [(r['sample'],r['task_index']) for r in final['samples']]==[(r['sample'],r['task_index']) for r in ref['samples']]
    data=records['full_aug'];metadata=[r['augmentation'] for r in data]
    audit=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],retained_updates=5000,
        training_episode_coverage=len({(r['task_index'],r['episode_index']) for r in data}),
        training_window_coverage=len({r['sample'] for r in data}),
        background_updates=sum(m['branch']=='native_support_surface_background' for m in metadata),
        optical_updates=sum(m['branch']=='official_external_optical' for m in metadata),
        all5000_inputs_exact_for_all4_settings=True,restore_probes_not_counted=True)
    assert audit['training_episode_coverage']==308 and audit['training_window_coverage']==1987
    assert audit['background_updates']==2509 and audit['optical_updates']==2491
    with (EV/'input_coverage_audit.json').open('x') as f:json.dump(audit,f,indent=2)
    target=EV/('final5000_CPU_'+os.environ['SLURM_JOB_ID']);target.mkdir(exist_ok=False)
    plot_validation(target,names,validations)
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for ax,field,title in zip(axes.flat,['action_loss','video_loss','alignment_loss','grad_norm'],
            ['Native action FM','Video FM, valid future windows only','Memory MSE: diagnostic for weight0 arm','Global pre-clip gradient norm']):
        for key,label in [('full_aug','Full action Aug'),('full_memory','Full action Memory')]:
            points=[r for r in records[key] if r.get(field) is not None]
            ax.plot([r['step'] for r in points],[r[field] for r in points],lw=.4,alpha=.6,label=label)
        ax.set(xlabel='Retained optimizer updates',title=title);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('All raw recorded points. No smoothing; lower losses do not establish control benefit.')
    for ext in ('png','pdf'):fig.savefig(target/('training_raw.'+ext),dpi=180)
    plt.close(fig)
    fields=['step','mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss','mean_alignment_loss']
    write_csv(target/'validation_points.csv',[dict(setting=k,**{field:v[field] for field in fields}) for k,values in zip(paths,validations) for v in values])
    inputs={str(p/name):sha(p/name) for p in paths.values() for name in ('updates.jsonl','validation_curve.jsonl','validation_05000.json')}
    manifest=dict(state='completed_CPU_actual5000_curves_AI_review_pending',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),source_contract_sha256=contract['identity_sha256'],inputs_sha256=inputs,
        models=models,coverage=audit,measured_steps={k:[r['step'] for r in v] for k,v in zip(paths,validations)},
        no_interpolation=True,no_new_measurements=True,AI_views=0,human_reviews=0,new_success_rate=None,goal_achieved=False,
        figures=[str(target/'validation_common.png'),str(target/'training_raw.png')])
    with (target/'manifest.json').open('x') as f:json.dump(manifest,f,indent=2)
    print({k:v for k,v in manifest.items() if k!='inputs_sha256'},flush=True)


if __name__=='__main__':main()
