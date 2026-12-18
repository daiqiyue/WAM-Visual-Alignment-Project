"""All recorded points only; fixed endpoint, no smoothing or checkpoint selection."""
import argparse
import ast
import datetime
import json
import os
from pathlib import Path
from v21.common import read, sha, digest, checked
from v32.training_common import HERE as BASE, ROOT, MODE, training_gate, completed

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser();parser.add_argument('--prepare', action='store_true');args=parser.parse_args()
    training, _ = training_gate()
    if args.prepare:
        sources = dict(training['sources'])
        for path in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):
            if path.suffix=='.py':ast.parse(path.read_text())
            sources[str(path.relative_to(ROOT))]=sha(path)
        controls = dict(augmentation='alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0',
            Memory='alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0',
            v30='alignment/v30/outputs/sampled_action5000_attempt0/sampled_visual_gradient_route/seed0')
        for folder in controls.values():
            for name in ['updates.jsonl','validation_curve.jsonl']:
                path=ROOT/folder/name;sources[str(path.relative_to(ROOT))]=sha(path)
        plan=dict(CPU_preflight=os.environ['SLURM_JOB_ID'],training_plan_sha256=training['identity_sha256'],
            controls=controls,raw_training_points=5000,recorded_validation_steps=[0,500,1000,2000,2500,3500,5000],
            figures=['validation_common.png','training_raw.png','expert_target_validation.png'],
            expert_target='Four original20 validation-domain expert action MSEs, same native labels/mask; baseline expert-endpoint metrics unavailable, never inferred from their FM or self-teacher losses',
            data_audit='All5000 raw sample/task/episode/augmentation records plus video-loss-valid pattern must match all3 controls; actual visited episodes/windows from retained rows only',
            selection='Fixed5000, all recorded points retained; no smoothing/interpolation/early-checkpoint selection',
            formal_or_reserved=False,goal_achieved=False,sources=sources)
        plan['identity_sha256']=digest(plan)
        with (HERE/'evidence/plan.json').open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
        print('CPU plotting/source plan prepared; no plot or new model result yet');return
    plan=checked(HERE/'evidence/plan.json');completed(plan['CPU_preflight'])
    proof=read(BASE/'evidence/full_admission.json');assert proof['passed'];completed(proof['CPU_job'])
    directory=Path(proof['runs'][0]['checkpoint']).parent
    records=lambda path:[json.loads(line) for line in path.read_text().splitlines()]
    raw=records(directory/'updates.jsonl');points=records(directory/'validation_curve.jsonl')
    assert len(raw)==5000 and [r['step'] for r in raw]==list(range(1,5001))
    assert [p['step'] for p in points]==plan['recorded_validation_steps']
    contrasts={}
    for key,folder in plan['controls'].items():
        reference=records(ROOT/folder/'updates.jsonl');assert len(reference)==5000
        assert all(all(a[k]==b[k] for k in ['sample','task_index','episode_index','augmentation']) and
                   (a['video_loss'] is None)==(b['video_loss'] is None) for a,b in zip(raw,reference))
        contrasts[key]=records(ROOT/folder/'validation_curve.jsonl')
        assert [p['step'] for p in contrasts[key]]==plan['recorded_validation_steps']
    out=HERE/'evidence/final5000';out.mkdir(exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=dict(augmentation='Augmentation',Memory='Uniform Memory',v30='Moving-clean target',expert='Expert action target')
    colors=dict(augmentation='#64748b',Memory='#d97706',v30='#9333ea',expert='#2563eb')
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for ax,(metric,title) in zip(axes.flat,[('mean_action_loss','Clean action FM'),('mean_background_action_loss','Background action FM'),('mean_official_optical_action_loss','Optical action FM'),('mean_video_loss','Video FM')]):
        for name,rows in dict(contrasts,expert=points).items():ax.plot([r['step'] for r in rows],[r[metric] for r in rows],'o-',label=labels[name],color=colors[name],ms=3)
        ax.set_title(title);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'validation_common.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,(metric,title) in zip(axes,[('action_loss','Main action FM'),('sampled_action_alignment_loss','Expert action endpoint MSE'),('video_loss','Video FM')]):
        rows=[r for r in raw if r[metric] is not None];ax.scatter([r['step'] for r in rows],[r[metric] for r in rows],s=2,alpha=.35)
        ax.set_title(title);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'training_raw.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for domain in ['clean','photometric','background','official_optical']:
        key='mean_'+domain+'_expert_sampled_action_loss';assert all(key in r for r in points)
        ax.plot([r['step'] for r in points],[r[key] for r in points],'o-',label=domain)
    ax.set_xlabel('Optimizer updates');ax.set_ylabel('Masked native expert action MSE');ax.grid(alpha=.2);ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/'expert_target_validation.png',dpi=160);plt.close(fig)
    coverage=dict(retained_updates=5000,episodes=len({r['episode_index'] for r in raw}),windows=len({r['sample'] for r in raw}),all5000_visits_and_augmentation_match_controls=True,
                  augmentation_branches={b:sum(r['augmentation']['branch']==b for r in raw) for b in sorted({r['augmentation']['branch'] for r in raw})})
    snapshot=dict(validation=points,all_controls=contrasts,coverage=coverage)
    (out/'recorded_points.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    (out/'learning_progress.md').write_text('# Recorded learning progress\n\nAll raw training points and all seven fixed validation points retained. No interpolation, smoothing or checkpoint selection. Common FM metrics are comparable across the four arms. Expert action endpoint MSE uses demonstration labels and is not comparable to previous moving-clean auxiliary MSE. Baseline expert-endpoint MSE is unavailable. These twenty validation windows cover ten episodes; full142 common diagnostics remain separate. No control benefit follows from loss alone.\n\n'+json.dumps(coverage,indent=2)+'\n')
    result=dict(passed=True,CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'],full_admission_sha256=sha(BASE/'evidence/full_admission.json'),
        coverage=coverage,actual_AI_figure_views=0,human_reviews=0,new_GPU_jobs=0,new_rollouts=0,goal_achieved=False,
        files={p.name:sha(p) for p in out.iterdir() if p.is_file()})
    with (HERE/'evidence/admission.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
