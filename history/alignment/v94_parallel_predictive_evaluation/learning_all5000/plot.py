"""Plot measured logs only after the three real training CPU proofs exist."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parent
SHARED=Path('/path/to/shared')
OUT=SHARED/'assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation/learning_all5000'
ARMS=['none','current','future']
LABELS=['No alignment','Current teacher','Future teacher']
COLORS=['#666666','#3975B7','#D87B28']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    proof_path=ROOT/'alignment/v93_parallel_predictive_main/completed.json'
    proof=json.loads(proof_path.read_text())
    assert proof['status']=='completed_all3_fixed5000_GPU_CPU_verified'
    assert not OUT.exists();OUT.mkdir(parents=True)
    sources={str(proof_path):sha(proof_path)};rawrows=[];validation=[];readouts=[]
    for arm in ARMS:
        r=next(r for r in proof['results'] if r['arm']==arm)
        assert r['updates']==5000 and r['coverage']['unique_episodes']==308
        directory=Path(r['checkpoints'][-1]['receipt']['path']).parent
        path=directory/'updates.jsonl';sources[str(path)]=sha(path)
        updates=[json.loads(line) for line in path.read_text().splitlines()]
        assert [r['step'] for r in updates]==list(range(1,5001))
        for row in updates:
            rawrows.append(dict(arm=arm,step=row['step'],sample=row['sample'],episode=row['episode_index'],
                action_FM=row['action_loss'],own_aux=row['representation_loss'],
                valid_teacher_groups=sum(row['teacher_readouts'].get('valid',[]))))
        for point in r['validation_points']:
            scope='full' if point['scope']=='full142' else 'short'
            path=directory/f"validation_{scope}_{point['step']:05d}.json"
            sources[str(path)]=sha(path);data=json.loads(path.read_text())
            validation.append(dict(arm=arm,step=point['step'],scope=scope,windows=data['windows'],episodes=data['episodes'],
                action_FM=data['mean_action_loss'],own_aux=data['mean_representation_loss']))
            if arm=='future' and scope=='full':
                for horizon in ['near','far']:
                    for camera in ['external','wrist']:
                        values=[s['common_true_future_metrics'][horizon][camera] for s in data['samples']
                                if s['common_true_future_metrics'][horizon] is not None]
                        avg={k:np.mean([v[k] for v in values]) for k in values[0]}
                        readouts.append(dict(step=point['step'],horizon=horizon,camera=camera,
                            absolute_to_zero_state=float(avg['absolute_MSE']/avg['zero_state_absolute_MSE']),
                            delta_to_zero_change=float(avg['delta_head_to_true_delta_MSE']/avg['zero_delta_MSE'])))
    for name,rows in [('training_raw.csv',rawrows),('validation_raw.csv',validation),('future_readouts.csv',readouts)]:
        with (BASE/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})

    def save(fig,name):
        for suffix in ['png','pdf']:fig.savefig(OUT/(name+'.'+suffix),bbox_inches='tight')
        plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for arm,label,color in zip(ARMS,LABELS,COLORS):
        for axis,scope in zip(axes[:2],['full','short']):
            points=[r for r in validation if r['arm']==arm and r['scope']==scope]
            axis.plot([r['step'] for r in points],[r['action_FM'] for r in points],'-o',ms=4,color=color,label=label)
        if arm!='none':
            points=[r for r in validation if r['arm']==arm and r['scope']=='full']
            axes[2].plot([r['step'] for r in points],[r['own_aux'] for r in points],'-o',ms=4,color=color,label=label)
    for axis,title in zip(axes,['Action FM: full142 /71 episodes','Action FM: short20 /10 episodes','Auxiliary loss: full142']):
        axis.set_title(title);axis.set_xlabel('Optimizer updates');axis.set_ylim(bottom=0);axis.grid(alpha=.18)
    axes[0].set_ylabel('Validation loss');axes[0].set_ylim(0,.006);axes[1].set_ylim(0,.003)
    axes[2].legend(frameon=False,fontsize=8);axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Clean validation: measured points; fixed5,000-update checkpoints',fontsize=12)
    fig.text(.5,-.04,'Full and short sets stay separate. Auxiliary targets differ; do not rank methods by their loss. No control/OOD results.',ha='center',fontsize=9)
    fig.tight_layout();save(fig,'validation')

    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for arm,label,color in zip(ARMS,LABELS,COLORS):
        rows=[r for r in rawrows if r['arm']==arm]
        x=np.array([r['step'] for r in rows]);y=np.array([r['action_FM'] for r in rows])
        axes[0].scatter(x,y,s=1,alpha=.045,color=color,rasterized=True)
        means=[np.mean(y[i:i+100]) for i in range(0,5000,100)]
        axes[0].plot(np.arange(50.5,5001,100),means,color=color,label=label)
        if arm!='none':
            valid=[r for r in rows if r['valid_teacher_groups']]
            axes[1].scatter([r['step'] for r in valid],[r['own_aux'] for r in valid],s=1,alpha=.05,color=color,rasterized=True)
            means=[np.mean([r['own_aux'] for r in rows[i:i+100] if r['valid_teacher_groups']]) for i in range(0,5000,100)]
            axes[1].plot(np.arange(50.5,5001,100),means,color=color,label=label)
    axes[0].set_yscale('log');axes[0].set_title('Training action FM (log scale)')
    axes[1].set_title('Training auxiliary loss (valid targets only)')
    for axis in axes:axis.set_xlabel('Optimizer updates');axis.set_ylabel('Loss');axis.grid(alpha=.18);axis.legend(frameon=False,fontsize=8)
    fig.text(.5,-.03,'Faint points are actual updates; lines are100-update means. All raw values, including invalid-target zeros, remain in CSV.',ha='center',fontsize=9)
    fig.tight_layout();save(fig,'training')

    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for label,color in zip(['near / external','near / wrist','far / external','far / wrist'],['#3975B7','#68A5C8','#D87B28','#BA536B']):
        horizon,camera=label.split(' / ');rows=[r for r in readouts if r['horizon']==horizon and r['camera']==camera]
        for axis,key in zip(axes,['absolute_to_zero_state','delta_to_zero_change']):
            axis.plot([r['step'] for r in rows],[r[key] for r in rows],'-o',color=color,ms=4,label=label)
    for axis,title in zip(axes,['Absolute MSE / zero-state input MSE','Delta MSE / zero-change MSE']):
        axis.set_title(title);axis.axhline(1,color='#777777',ls='--',lw=1);axis.set_xlabel('Optimizer updates');axis.set_ylabel('Ratio (lower is better)');axis.grid(alpha=.18)
    axes[0].set_ylim(.85,1.15);axes[1].set_ylim(.95,1.3);axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Future branch: full142-window readout diagnostics',fontsize=12)
    fig.text(.5,-.03,'Zeroing inputs can shift their distribution. Delta cosine is unavailable. These diagnostics do not prove control gains.',ha='center',fontsize=9)
    fig.tight_layout();save(fig,'future_readouts')
    artifacts={str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.iterdir()}
    assert sum(v['bytes'] for v in artifacts.values())<5_000_000
    record=dict(status='completed_actual_all3_learning_plots',CPU_job=os.environ.get('SLURM_JOB_ID'),
        sources=sources,artifacts=artifacts,raw_training_rows=len(rawrows),new_GPU_computation=0,new_training_updates=0,new_rollouts=0,
        scope='Independent clean validation and recorded training only; no model selection, convergence or control/OOD gain claim')
    (BASE/'completed.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record['status'],len(artifacts),'artifacts',sum(v['bytes'] for v in artifacts.values()),'bytes',flush=True)


if __name__=='__main__':main()
