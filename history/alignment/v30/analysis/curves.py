import json
import os
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from v26.analysis.curves import plot_validation
from v13.orchestration.audit import write_csv
from .common import EV, ROOT, read, sha, gate, admitted_model, source_gate


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def save(fig, target, name):
    for suffix in ['png', 'pdf']: fig.savefig(target/(name+'.'+suffix), dpi=180)
    plt.close(fig)


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['SLURM_JOB_ID']
    contract = gate(); model = admitted_model(); training, old, _ = source_gate()
    reference = ROOT/'alignment/v21/outputs'/old['labels']['full']
    prior=read(ROOT/'alignment/v29/evidence/full_admission.json')
    paths = dict(aug=reference/'native_official_aug/seed0',
                 memory=reference/'native_official_memory/seed0', v29=Path(prior['runs'][0]['checkpoint']).parent, sampled=Path(model['checkpoint']).parent)
    labels = ['Augmentation baseline', 'Uniform Memory', 'v29 direct-head auxiliary', 'v30 visual auxiliary route']
    updates = {k:rows(p/'updates.jsonl') for k,p in paths.items()}
    validations = {k:rows(p/'validation_curve.jsonl') for k,p in paths.items()}
    for values in updates.values(): assert [r['step'] for r in values] == list(range(1,5001))
    for key, values in updates.items():
        for a,b in zip(updates['aug'], values):
            assert all(a[k] == b[k] for k in ['step','sample','task_index','episode_index','augmentation']), (key,a['step'])
            assert (a['video_loss'] is None) == (b['video_loss'] is None)
    for key, values in validations.items():
        assert [r['step'] for r in values] == contract['fixed_validation_steps']
        for a,b in zip(validations['aug'], values):
            assert a['windows'] == b['windows'] == 20 and a['episodes'] == b['episodes'] == 10
            a_full=read(paths['aug']/f"validation_{a['step']:05d}.json")
            b_full=read(paths[key]/f"validation_{b['step']:05d}.json")
            assert all(a[k]==a_full[k] for k in a if k.startswith('mean_'))
            assert all(b[k]==b_full[k] for k in b if k.startswith('mean_'))
            assert [(r['sample'],r['task_index']) for r in a_full['samples']] == [(r['sample'],r['task_index']) for r in b_full['samples']]
    data=updates['sampled']; metadata=[r['augmentation'] for r in data]
    coverage=dict(passed=True, retained_optimizer_updates=5000, CPU_job=os.environ['SLURM_JOB_ID'],
        episodes=len({(r['task_index'],r['episode_index']) for r in data}), windows=len({r['sample'] for r in data}),
        background_updates=sum(r['branch']=='native_support_surface_background' for r in metadata),
        optical_updates=sum(r['branch']=='official_external_optical' for r in metadata),
        all5000_inputs_exact_for_all4_settings=True, rolled_back_restore_probes_excluded=True)
    assert (coverage['episodes'],coverage['windows'],coverage['background_updates'],coverage['optical_updates']) == (308,1987,2509,2491)
    target=EV/('final5000_CPU_'+os.environ['SLURM_JOB_ID']); target.mkdir(exist_ok=False)
    plot_validation(target, labels, list(validations.values()))
    fig,axes=plt.subplots(3,2,figsize=(11,10),constrained_layout=True)
    fields=['action_loss','video_loss','sampled_action_alignment_loss','descriptive_memory_MSE','grad_norm','teacher_preclip_action_mean_square']
    titles=['Native action FM','Video FM (valid windows)','Sampled-action MSE: actual auxiliary',
            'Memory MSE: descriptive only','Global pre-clip gradient norm','Moving clean target energy']
    for ax,field,title in zip(axes.flat, fields, titles):
        points=[r for r in data if r.get(field) is not None]
        ax.plot([r['step'] for r in points],[r[field] for r in points],lw=.45,alpha=.65)
        ax.set(xlabel='Retained optimizer updates',title=title); ax.grid(alpha=.2)
    fig.suptitle('Every raw update point; targets, units and sampled windows differ across objectives.')
    save(fig,target,'training_raw')
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    suffixes=['action_loss','translation_RMS','rotation_RMS','gripper_disagreement_fraction']
    titles=['Normalized preclip sampled-action MSE','Applied translation RMS','Applied rotation RMS','Applied gripper disagreement']
    for ax,suffix,title in zip(axes.flat,suffixes,titles):
        for domain in ['clean','photometric','background','official_optical']:
            field='mean_'+domain+'_sampled_'+suffix
            points=validations['sampled']; assert all(field in p for p in points)
            ax.plot([p['step'] for p in points],[p[field] for p in points],'o-',label=domain,markersize=3)
        ax.set(xlabel='Retained optimizer updates',title=title); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Fixed20 validation windows/10 episodes. Clean self-identity zero is mechanical, not accuracy.')
    save(fig,target,'sampled_validation')
    fields=['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss',
            'mean_photometric_sampled_action_loss','mean_background_sampled_action_loss','mean_official_optical_sampled_action_loss']
    points=[dict(setting=k,step=r['step'],**{field:r.get(field) for field in fields}) for k,vs in validations.items() for r in vs]
    write_csv(target/'validation_points.csv',points)
    late={}
    for field in fields:
        a,b=[r for r in validations['sampled'] if r['step'] in [3500,5000]]
        late[field]=dict(step3500=a[field],step5000=b[field],percent_change=100*(b[field]/a[field]-1) if a[field] else None)
    hashes={str(p/name):sha(p/name) for p in paths.values() for name in ['updates.jsonl','validation_curve.jsonl','validation_05000.json']}
    result=dict(state='completed_CPU_all5000_curves_AI_review_pending',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),source_contract_sha256=contract['identity_sha256'],
        checkpoint_sha256=model['sha256'],input_hashes=hashes,coverage=coverage,raw_points_retained=True,
        interpolation=False,measurements_not_smoothed=True,measured_steps=contract['fixed_validation_steps'],
        measured_late_changes=late,windows=20,episodes=10,complete142_endpoint_separate=True,
        figures=[str(target/(name+'.png')) for name in ['validation_common','training_raw','sampled_validation']],
        new_success_rate=None,AI_views=0,human_reviews=0,formal_or_reserved=False,goal_achieved=False)
    for name,content in [('manifest.json',result),('recorded_points.json',dict(training=data,validation=validations)),('input_coverage_audit.json',coverage)]:
        with (target/name).open('x') as f:json.dump(content,f,indent=2)
    lines=['# v30 measured learning progress','',
        'All5000 raw updates and every fixed validation point are retained. No checkpoint selection or interpolation.',
        'Sampled-action MSE is in normalized preclip action units. Memory MSE is a different descriptive metric.',
        'The detached clean target moves with the policy. A smaller discrepancy or clean self-identity zero is not evidence of action accuracy or OOD success.',
        'Applied translation, rotation and gripper diagnostics have different units and are reported separately.',
        'All5000 data visits match all three controls:308 episodes/1987 unique windows; restore probes are excluded.',
        'The20-window/10-episode curves and142-window/71-episode common diagnostics remain separate. Multiple views/tokens/noises are not independent demonstrations.',
        '', 'Measured late3500–5000 changes:', '', json.dumps(late,indent=2),
        '', 'Use the paired40 closed-loop report for control evidence. No inference from lower losses to success.']
    with (target/'learning_progress.md').open('x') as f:f.write('\n\n'.join(lines)+'\n')
    print({k:v for k,v in result.items() if k!='input_hashes'},flush=True)


if __name__=='__main__':main()
