"""Real raw train and fixed142-window validation curves, no new model compute."""
from pathlib import Path
import csv
import json
import os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v45_learning10000')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT,SHARED,digest,now,sha,write
from v34 import safe_storage

BASE=Path(__file__).resolve().parent
OUTPUT=SHARED/'assets/cosmos_visual_alignment/v45_motion_saliency/learning10000_v1'

def main():
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for path,expected in plan['sources'].items():assert sha(ROOT/path)==expected,path
    result=json.loads((ROOT/'alignment/v45/review10000_v2/result.json').read_text())
    assert result['status']=='completed_CPU_verified_existing_logs' and result['step']==10000
    safe_storage.BASE=BASE;safe_storage.storage_check(5_000_000)
    OUTPUT.mkdir(parents=True,exist_ok=False);(BASE/'results').symlink_to(OUTPUT,target_is_directory=True)
    figure,axes=plt.subplots(1,3,figsize=(13,3.7),layout='constrained')
    summaries={};sources={};csv_rows=[]
    for arm,label,color in [('baseline','No alignment','#64748b'),('patch','Uniform Theia','#2563eb'),('motion','Motion-weighted Theia','#ea580c')]:
        train=[];points={};excluded=[]
        for segment in plan['folders'][arm]:
            folder=ROOT/segment['folder'];first,last=segment['first_step'],segment['last_step']
            path=folder/'updates.jsonl';sources[str(path)]=sha(path)
            train.extend(r for line in path.read_text().splitlines() if first<=(r:=json.loads(line))['step']<=last)
            for path in sorted(folder.glob('validation_*.json')):
                step=int(path.stem.split('_')[-1]);v=json.loads(path.read_text());sources[str(path)]=sha(path)
                if step>last:continue
                if v.get('windows')!=142 or v.get('episodes')!=71:
                    excluded.append(dict(path=str(path),reason='different validation scope',windows=v.get('windows'),episodes=v.get('episodes')));continue
                if step in points:assert points[step]==v,'Do not silently merge disagreeing repeats'
                points[step]=v
        steps=[r['step'] for r in train]
        assert steps==list(range(1,10001)),(arm,len(steps),steps[:1],steps[-1:])
        values=np.array([r['action_loss'] for r in train])
        axes[0].plot(steps,values,color=color,alpha=.10,lw=.3)
        axes[0].plot(steps[99:],np.convolve(values,np.ones(100)/100,mode='valid'),color=color,lw=1,label=label)
        ordered=sorted(points);assert ordered[-1]==10000
        axes[1].plot(ordered,[points[s]['mean_action_loss'] for s in ordered],'o-',ms=3,lw=1,color=color,label=label)
        if arm!='baseline':
            key='mean_uniform_alignment_loss' if arm=='motion' else 'mean_alignment_loss'
            axes[2].plot(ordered,[points[s][key] for s in ordered],'o-',ms=3,lw=1,color=color,label=label)
        for row in train:csv_rows.append(dict(arm=arm,kind='train',step=row['step'],action_FM=row['action_loss'],uniform_teacher_loss=row.get('uniform_alignment_loss') if arm!='baseline' else None,weighted_teacher_loss=row.get('alignment_loss') if arm!='baseline' else None,video_FM=row.get('video_loss')))
        for step,v in sorted(points.items()):csv_rows.append(dict(arm=arm,kind='validation142',step=step,action_FM=v['mean_action_loss'],uniform_teacher_loss=v.get('mean_uniform_alignment_loss',v.get('mean_alignment_loss')),weighted_teacher_loss=v.get('mean_alignment_loss'),video_FM=None))
        bins=[]
        for start in range(0,10000,1000):
            chunk=train[start:start+1000]
            bins.append(dict(first_step=start+1,last_step=start+1000,mean_action_FM=float(np.mean([r['action_loss'] for r in chunk])),mean_video_FM=float(np.mean([r['video_loss'] for r in chunk if r.get('video_loss') is not None]))))
        summaries[arm]=dict(train_updates=10000,train1000update_bins=bins,
            validation_points=[dict(step=s,**{k:v for k,v in points[s].items() if k!='samples'}) for s in ordered],
            unavailable_or_excluded_validation_points=excluded)
    for axis,title,ylabel in zip(axes,['Action training: raw +100-update guide','Action validation: all142 windows','Uniform teacher readout: validation'],['FM loss','FM loss','Cosine loss']):
        axis.set(title=title,xlabel='Optimizer updates',ylabel=ylabel);axis.spines[['top','right']].set_visible(False);axis.legend(fontsize=7)
    figure.suptitle('Clean LIBERO-10 · seed0 · raw measured points · no OOD result',fontsize=11)
    for suffix in ['png','pdf']:figure.savefig(OUTPUT/f'curves.{suffix}',dpi=160)
    plt.close(figure)
    with (OUTPUT/'raw_points.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(csv_rows[0]));w.writeheader();w.writerows(csv_rows)
    write(OUTPUT/'summary.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],arms=summaries,sources_sha256=sources,
        train_validation_loss_noise_protocols_differ=True,interpretation='Raw train points retained;100-update averages only a visual guide. Validation repeats are not independent episodes. Missing points not interpolated. Uniform teacher readout comparable; weighted objective is not cross-ranked. No control or OOD benefit inferred.',new_training=0,new_GPU_compute=0,new_rollouts=0))
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],summary=str(OUTPUT/'summary.json'),summary_sha256=sha(OUTPUT/'summary.json'),figure=str(OUTPUT/'curves.png'),actual_figure_review='pending'))
    print(json.dumps(dict(status='completed',arms=list(summaries),raw_training_rows=30000)))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_plot_no_training_or_evaluation_impact',utc=now(),error=traceback.format_exc()))
        raise
