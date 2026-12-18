"""All committed20k-50k losses and fixed142-window validation, CPU only."""
from pathlib import Path
import csv
import json
import os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v42_baseline50000_plot')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT,SHARED,digest,now,sha,write
from v34 import safe_storage

BASE=Path(__file__).resolve().parent
OUTPUT=SHARED/'assets/cosmos_visual_alignment/v42_long_fullscratch/baseline50000_learning_v1'


def main():
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for name,expected in p['sources'].items():assert sha(ROOT/name)==expected,name
    review=json.loads((ROOT/'alignment/v42/baseline50000_review.json').read_text());assert review['status']=='completed_readonly_actual50000_review'
    train=[];points={};sources={};records=[]
    for target in [30000,40000,50000]:
        proof=json.loads((ROOT/f'alignment/v42/scratch_baseline_{target}_verified.json').read_text())
        assert proof['status']=='completed' and proof['target']==target
        folder=Path(proof['checkpoint']).parent;path=folder/'updates.jsonl'
        rows=[json.loads(s) for s in path.read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(target-9999,target+1));train.extend(rows);sources[str(path)]=sha(path)
        for q in sorted(folder.glob('validation_*.json')):
            step=int(q.stem.split('_')[-1]);value=json.loads(q.read_text())
            assert value['windows']==142 and value['episodes']==71
            assert target-10000<=step<=target
            if step in points:assert value==points[step]
            points[step]=value;sources[str(q)]=sha(q)
    assert [r['step'] for r in train]==list(range(20001,50001))
    ordered=sorted(points);assert ordered==list(range(20000,50001,2500))
    keys=[r['sample'] for r in points[20000]['samples']]
    assert all([r['sample'] for r in value['samples']]==keys for value in points.values())
    values=np.array([r['action_loss'] for r in train]);assert np.isfinite(values).all() and (values>0).all()
    safe_storage.BASE=BASE;safe_storage.storage_check(5_000_000)
    OUTPUT.mkdir(parents=True,exist_ok=False);(BASE/'results').symlink_to(OUTPUT,target_is_directory=True)
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    x=np.array([r['step'] for r in train])/1000
    axes[0].plot(x,values,lw=.35,alpha=.15,color='#64748b',label='All raw training points')
    axes[0].plot(x[99:],np.convolve(values,np.ones(100)/100,mode='valid'),lw=1,color='#2563eb',label='100-update visual guide')
    axes[0].set(yscale='log',title='Action training: raw + visual guide',ylabel='Action FM (log scale)')
    axes[1].plot(np.array(ordered)/1000,[points[s]['mean_action_loss'] for s in ordered],'o-',ms=4,lw=1.2,color='#2563eb')
    axes[1].set(title='All fixed held-out validation points',ylabel='Action FM (142 windows /71 episodes)')
    for step in [40000,50000]:axes[1].annotate(f"{points[step]['mean_action_loss']:.5f}",(step/1000,points[step]['mean_action_loss']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    axes[0].legend(fontsize=7)
    for axis in axes:axis.set_xlabel('Optimizer updates (thousands)');axis.spines[['top','right']].set_visible(False)
    fig.suptitle('Full random native actor + bridge · no alignment · seed0 · clean LIBERO-10 post-training',fontsize=10)
    for extension in ['png','pdf']:fig.savefig(OUTPUT/f'curves.{extension}',dpi=160)
    plt.close(fig)
    for r in train:records.append(dict(kind='training',step=r['step'],action_FM=r['action_loss'],video_FM=r.get('video_loss')))
    for step,value in sorted(points.items()):records.append(dict(kind='fixed_validation142',step=step,action_FM=value['mean_action_loss'],video_FM=None))
    with (OUTPUT/'raw_points.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    write(OUTPUT/'summary.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=p['identity_sha256'],
        raw_train_points=30000,validation_points=[dict(step=s,**{k:v for k,v in points[s].items() if k!='samples'}) for s in ordered],
        sources_sha256=sources,train_and_validation_noise_and_sample_protocols_differ=True,
        interpretation='All raw points preserved; smoothing only a guide. Last10k has intermediate rebound and endpoint2.838% decrease,39/71episodes lower. No control result or automatic continuation from these curves.',
        new_training=0,new_GPU_compute=0,new_rollouts=0))
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(OUTPUT/'summary.json'),figure=str(OUTPUT/'curves.png'),actual_figure_review='pending'))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_plot_no_training_impact',utc=now(),error=traceback.format_exc()))
        raise
