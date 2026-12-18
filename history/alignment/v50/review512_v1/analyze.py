"""All predeclared qualification points; existing logs only, no model compute."""
from pathlib import Path
import csv
import json
import os
import statistics
import subprocess

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v50_review512')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT, SHARED, now, sha, digest, write
from v34 import safe_storage

BASE = Path(__file__).resolve().parent
RUN = ROOT / 'alignment/v50'
OUT = RUN / 'outputs/dinov3_smallfit512_attempt0/warm_theia/seed0'
OUTPUT = SHARED / 'assets/cosmos_visual_alignment/v50_dinov3_teacher/review512_v1'


def summarize(value):
    result = {k: v for k, v in value.items() if k != 'samples'}
    for key in ['current_external', 'current_wrist', 'future_external',
                'future_wrist', 'teacher_repeat_current_future_loss']:
        measured = [r[key] for r in value['samples'] if r[key] is not None]
        result[key] = dict(mean=statistics.mean(measured) if measured else None,
                           measured_windows=len(measured))
    per_window = [statistics.mean([r[k] for k in ['future_external', 'future_wrist']
                                  if r[k] is not None])
                  for r in value['samples'] if r['future_external'] is not None]
    result['future_predicted_loss'] = statistics.mean(per_window) if per_window else None
    result['correct_over_wrong_windows'] = sum(r['correct_over_wrong_task_margin'] > 0
                                               for r in value['samples'])
    return result


def main():
    plan = json.loads((BASE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    proof = json.loads((RUN / 'dinov3_smallfit512_verified.json').read_text())
    assert proof['status'] == 'completed' and proof['updates'] == 512
    assert proof['all340_parameters_optimizer_RNG_nextupdate_exact']
    assert proof['native_sampler_exact_teacher_loss_only']
    assert proof['alignment_updates_action_read_video_LoRA']
    assert proof['plan_sha256'] == plan['qualification_plan_sha256']
    ids = [str(proof['GPU_job']), str(proof['CPU_job'])]
    raw = subprocess.check_output(['sacct', '-j', ','.join(ids), '-n', '-P',
                                   '--format=JobIDRaw,State,ExitCode'], text=True, timeout=45)
    states = {p[0]:p[1:3] for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert len(states) == 2 and all(v == ['COMPLETED','0:0'] for v in states.values())
    sources = {}
    all_points = {}
    raw_points = []
    for kind, prefix, count in [('train4', 'train_probe', 4), ('validation20', 'validation', 20)]:
        values = {}
        for step in plan['steps']:
            p = OUT / f'{prefix}_{step:05d}.json'
            value = json.loads(p.read_text()); sources[str(p)] = sha(p)
            assert value['windows'] == count
            values[step] = value
            for r in value['samples']:
                raw_points.append(dict(kind=kind,step=step,**r))
        assert all([r['sample'] for r in v['samples']] ==
                   [r['sample'] for r in values[0]['samples']] for v in values.values())
        all_points[kind] = values
    train_keys = {r['sample'].split(':')[0] for r in all_points['train4'][0]['samples']}
    val_keys = {r['sample'].split(':')[0] for r in all_points['validation20'][0]['samples']}
    assert not train_keys & val_keys and len(val_keys) == 10
    updates_path = OUT / 'updates.jsonl'
    updates = [json.loads(s) for s in updates_path.read_text().splitlines()]
    assert [r['step'] for r in updates] == list(range(1,513))
    assert len({r['sample'] for r in updates}) == 4
    sources[str(updates_path)] = sha(updates_path)
    points = {k: {str(s):summarize(v) for s,v in values.items()}
              for k,values in all_points.items()}
    relative = {}
    for kind in points:
        relative[kind] = {key:100*(points[kind]['512'][key]/points[kind]['0'][key]-1)
                          for key in ['mean_action_loss','mean_alignment_loss']}
    safe_storage.BASE = BASE
    safe_storage.storage_check(5_000_000)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(OUTPUT, target_is_directory=True)
    fig, axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    x = plan['steps']
    for axis, key, title in [(axes[0,0],'action_loss','Raw action training'),
                              (axes[0,1],'alignment_loss','Raw DINO patch training')]:
        axis.plot([r['step'] for r in updates],[r[key] for r in updates],lw=.5,alpha=.6)
        axis.set(title=title,ylabel='Loss')
    for kind,label in [('train4','Fixed 4 training windows'),('validation20','Held-out 20 windows')]:
        axes[0,2].plot(x,[points[kind][str(s)]['mean_action_loss'] for s in x],'o-',label=label)
        axes[1,0].plot(x,[points[kind][str(s)]['mean_alignment_loss'] for s in x],'o-',label=label)
    axes[0,2].set(title='Fixed-noise action readout',ylabel='Action FM')
    axes[1,0].set(title='DINO patch readout',ylabel='Cosine loss')
    axes[1,0].plot(x,[points['validation20'][str(s)]['mean_wrong_task_alignment_loss'] for s in x],
                   'x--',label='Held-out wrong-task labels')
    for key,label in [('current_external','Current external'),('current_wrist','Current wrist'),
                       ('future_external','Future external'),('future_wrist','Future wrist')]:
        axes[1,1].plot(x,[points['validation20'][str(s)][key]['mean'] for s in x],'o-',label=label)
    axes[1,1].set(title='Held-out time / view readout',ylabel='Cosine loss')
    axes[1,2].plot(x,[points['validation20'][str(s)]['future_predicted_loss'] for s in x],
                   'o-',label='Predicted future')
    axes[1,2].plot(x,[points['validation20'][str(s)]['teacher_repeat_current_future_loss']['mean'] for s in x],
                   'x--',label='Repeat current teacher')
    axes[1,2].set(title='Held-out future reference',ylabel='Cosine loss')
    for axis in axes.flat:
        axis.set_xlabel('Optimizer updates');axis.spines[['top','right']].set_visible(False)
        if axis.get_legend_handles_labels()[0]:axis.legend(fontsize=7)
    fig.suptitle('DINOv3 teacher qualification · all measured points · no control / OOD result',fontsize=11)
    for extension in ['png','pdf']:fig.savefig(OUTPUT/f'curves.{extension}',dpi=160)
    plt.close(fig)
    fields=list(raw_points[0])
    with (OUTPUT/'raw_readouts.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(raw_points)
    source_proof=RUN/'dinov3_smallfit512_verified.json'
    result=dict(status='completed_CPU_existing_logs',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],qualification_proof_sha256=sha(source_proof),
        points=points,first_to_last_relative_percent=relative,
        updates=512,independent_training_windows=4,training_episodes=len(train_keys),validation_windows=20,
        validation_episodes=10,allocated_GPU_seconds=proof['allocated_GPU_seconds'],
        teacher_cost_checkpoint_scope=proof['teacher_training_cost'],sources_sha256=sources,
        teacher_cost_scope='Saved before post-checkpoint restore/sampler probes; not full qualification teacher cost.',
        learning_scope='Four repeated training windows, not512 independent demonstrations. Held-out qualification20windows/10episodes, not main142/71.',
        unavailable=['heldout video FM curve','per-view repeat-current future teacher reference'],
        inference_teacher_absent=True,new_training=0,new_GPU_compute=0,new_rollouts=0,
        interpretation='Within-teacher learnability and damage screen only. Different-teacher loss units not ranked; future reference is a privileged loss-only reference. No OOD or main-training admission inferred.')
    write(OUTPUT/'summary.json',result)
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        summary=str(OUTPUT/'summary.json'),summary_sha256=sha(OUTPUT/'summary.json'),
        figure=str(OUTPUT/'curves.png'),actual_figure_review='pending'))
    print(json.dumps(dict(status='completed',relative=relative,new_rollouts=0)))


if __name__ == '__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_review_no_training_or_evaluation_impact',utc=now(),error=traceback.format_exc()))
        raise
