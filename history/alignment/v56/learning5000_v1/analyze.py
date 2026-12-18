"""All first5k paired main-trial measurements, not a control success claim."""
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v56_learning5000')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from v56.common import ARMS, execution_plan, location

BASE = Path(__file__).resolve().parent


def main():
    plan = json.loads((BASE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT/name) == expected, name
    science = execution_plan()
    assert science['identity_sha256'] == plan['scientific_plan_sha256']
    proofs = {a: json.loads((ROOT/f'alignment/v56/{a}_endpoint_5000_verified.json').read_text()) for a in ARMS}
    ids = {str(p[k]) for p in proofs.values() for k in ['training_job','CPU_job']}
    raw = subprocess.check_output(['sacct','-X','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]:dict(state=p[1],exit_code=p[2],seconds=int(p[3])) for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states)==ids and all(s['state']=='COMPLETED' and s['exit_code']=='0:0' for s in states.values())
    safe_storage.BASE=BASE
    storage=safe_storage.storage_check(10_000_000)
    output=SHARED/'assets/cosmos_visual_alignment/v56_attention_main/learning5000_v1'
    output.mkdir(parents=True,exist_ok=False)
    (BASE/'results').symlink_to(output,target_is_directory=True)
    figure,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    measured,rows_by_arm,samples_by_arm={}, {}, {}
    colors=['#64748b','#2563eb']
    for arm,color in zip(ARMS,colors):
        proof=proofs[arm]
        assert proof['status']=='completed' and proof['all340_parameters_optimizer_RNG_nextupdate_verified']
        assert proof['native_sampler_label_free'] and proof['target']==5000
        folder=location(arm,5000)
        rows=[json.loads(line) for line in (folder/'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(1,5001))
        rows_by_arm[arm]=rows
        columns=['step','sample','episode_index','task_index','action_loss','video_loss','alignment_loss',
                 'semantic_attention_KL','uniform_attention_KL','attention_loss','attention_target_eligible']
        with (output/(arm+'_raw_train.csv')).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            writer.writerows({k:r[k] for k in columns} for r in rows)
        points=[]
        for original in proof['points']:
            step=original['step'];value=json.loads((folder/f'validation_{step:05d}.json').read_text())
            assert value['episodes']==71 and value['windows']==142
            point=dict(step=step)
            for field in ['action_loss','alignment_loss','semantic_attention_KL','uniform_attention_KL']:
                points_for_metric=[r[field] for r in value['samples'] if r[field] is not None]
                assert points_for_metric
                point[field]=statistics.mean(points_for_metric)
                point[field+'_windows']=len(points_for_metric)
                assert abs(point[field]-original['mean_'+field])<1e-10
            points.append(point)
            if step==5000:samples_by_arm[arm]={r['sample']:r for r in value['samples']}
        with (output/(arm+'_validation.csv')).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
        for axis,field in zip(axes[0],['action_loss','video_loss','alignment_loss']):
            valid=[r for r in rows if r[field] is not None]
            xs,ys=[r['step'] for r in valid],[r[field] for r in valid]
            axis.plot(xs,ys,color=color,lw=.3,alpha=.13)
            axis.plot(xs[99:],np.convolve(ys,np.ones(100)/100,mode='valid'),color=color,lw=1,label=arm)
        xs=[p['step'] for p in points]
        axes[1,0].plot(xs,[p['action_loss'] for p in points],'o-',color=color,label=arm)
        axes[1,1].plot(xs,[p['alignment_loss'] for p in points],'o-',color=color,label=arm)
        for field,style,label in [('semantic_attention_KL','-','Theia-change'),('uniform_attention_KL','--','Uniform')]:
            axes[1,2].plot(xs,[p[field] for p in points],marker='o',ms=3,ls=style,color=color,label=arm+' / '+label)
        measured[arm]=dict(points=points,train_episodes=proof['train_episodes'],train_windows=proof['train_windows'],
            checkpoint_sha256=proof['checkpoint_sha256'],proof_sha256=sha(ROOT/f'alignment/v56/{arm}_endpoint_5000_verified.json'),
            raw_training_log_sha256=sha(folder/'updates.jsonl'),
            validation_file_SHAs={p.name:sha(p) for p in folder.glob('validation_*.json')},
            actual_measured_train_points={k:sum(r[k] is not None for r in rows) for k in ['action_loss','video_loss','alignment_loss']},
            eligible_attention_train_windows=sum(r['attention_target_eligible'] for r in rows),
            allocated_first5k_GPU_seconds=proof['allocated_segment_GPU_seconds'],teacher_cost_checkpoint_scope=proof['teacher_cost_checkpoint_scope'])
    first,second=[rows_by_arm[a] for a in ARMS]
    assert [(r['sample'],r['episode_index'],r['task_index'],r['attention_target_eligible']) for r in first]==[(r['sample'],r['episode_index'],r['task_index'],r['attention_target_eligible']) for r in second]
    assert measured[ARMS[0]]['points'][0]==measured[ARMS[1]]['points'][0]
    a,b=[samples_by_arm[a] for a in ARMS];assert set(a)==set(b)
    episodes={}
    for sample in sorted(a):
        episodes.setdefault(sample.split(':')[0],[]).append((a[sample]['action_loss'],b[sample]['action_loss']))
    pairs=[dict(episode=e,uniform=statistics.mean(r[0] for r in values),motion=statistics.mean(r[1] for r in values)) for e,values in sorted(episodes.items())]
    assert len(pairs)==71
    final_a,final_b=[measured[a]['points'][-1] for a in ARMS]
    comparison=dict(relative_action_FM_motion_vs_uniform_percent=100*(final_b['action_loss']/final_a['action_loss']-1),
                    episodes_motion_lower=sum(r['motion']<r['uniform'] for r in pairs),
                    episodes_motion_higher=sum(r['motion']>r['uniform'] for r in pairs),all71episodepairs=pairs)
    for axis,title in zip(axes[0],['Action train / FM','Video train / FM','Theia point train / cosine loss']):
        axis.set(title=title,xlabel='Optimizer updates',ylabel='Loss')
    for axis,title in zip(axes[1],['Action validation /142 windows','Theia point validation','Attention validation /same readouts']):
        axis.set(title=title,xlabel='Optimizer updates',ylabel='Loss')
    axes[0,0].legend(fontsize=7);axes[1,0].legend(fontsize=7);axes[1,2].legend(fontsize=6)
    for axis in axes.flat:axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Paired attention targets / independent C0 / all clean LIBERO-10 / actual first5k\nAll raw points +100 measured-value guide; all actual validation points; no OOD control claim')
    for ext in ['png','pdf']:figure.savefig(output/('curves.'+ext),dpi=150)
    plt.close(figure)
    result=dict(status='completed_CPU_paired_first5000_learning',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],arms=measured,comparison=comparison,scheduler=states,storage=storage,
        raw_training_rows=10000,independent_initial_validation_exact=True,training_samples_masks_exact=True,
        new_policy_updates=0,new_rollouts=0,video_validation='unavailable: not measured by frozen runtime',
        interpretation='First5k of fixed20k; loss/attention readouts not closed-loop success.100measured-value guide spans variable update gaps for sparsevideo loss. No target/lambda/checkpoint changes.')
    write(output/'summary.json',result)
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(output/'summary.json')))
    print(json.dumps(dict(status='completed',motion_vs_uniform_FM_percent=comparison['relative_action_FM_motion_vs_uniform_percent'])))


if __name__=='__main__':main()
