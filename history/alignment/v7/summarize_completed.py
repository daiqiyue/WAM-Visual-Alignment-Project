"""CPU-only, source-indexed figures from completed runs; no interpolation."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
ASSETS = Path(json.loads((ROOT/'alignment/v6/storage.json').read_text())['assets_root'])
DEST = ASSETS/'generated_data/alignment/v7/figures'
MODES = ['warm_baseline', 'warm_dinov2', 'warm_theia']
LABELS = ['No alignment', 'DINOv2 alignment', 'Theia alignment']
COLORS = ['#737373', '#3684bf', '#e58b33']

def read(path):
    return list(csv.DictReader(Path(path).open()))

def save(fig, name):
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(DEST/f'{name}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)

def main():
    summary=json.loads((BASE/'evidence/closedloop_summary.json').read_text())
    assert summary['status']=='completed' and summary['valid']==120
    assert summary['initial_pairing_verified']==summary['expected_pairs']==80
    DEST.mkdir(parents=True, exist_ok=True)
    alias=BASE/'figures'
    if alias.is_symlink(): assert alias.resolve()==DEST.resolve()
    else:
        assert not alias.exists()
        alias.symlink_to(DEST, target_is_directory=True)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    points=read(BASE/'training_validation_points.csv')
    fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    for mode,label,color in zip(MODES,LABELS,COLORS):
        rows=[x for x in points if x['mode']==mode]
        steps=[int(x['step']) for x in rows]
        axs[0].plot(steps,[float(x['action_loss']) for x in rows],'-o',label=label,color=color)
        if mode!='warm_baseline':
            axs[1].plot(steps,[float(x['alignment_loss']) for x in rows],'-o',label=label,color=color)
    axs[0].set_title('Validation action flow-matching loss')
    axs[1].set_title('Validation teacher alignment loss (1 - cosine)')
    axs[1].set_ylim(0,1.08)
    for ax in axs:
        ax.set_xlabel('Optimizer updates');ax.set_xticks([0,1000,2000]);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('C0 warm-start, seed 0 | 20 fixed validation windows\nMarkers are actual measurements; teacher scales are not directly comparable',fontsize=11)
    save(fig,'warm_validation_loss')
    fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    for mode,label,color in zip(MODES,LABELS,COLORS):
        path=BASE/'outputs/full_data2000_attempt0'/mode/'seed0/updates.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows)==2000 and [r['step'] for r in rows]==list(range(1,2001))
        for ax,key in zip(axs,['action_loss','video_loss','alignment_loss']):
            valid=[r for r in rows if r[key] is not None]
            if key=='alignment_loss' and mode=='warm_baseline':continue
            xs=np.array([r['step'] for r in valid]);ys=np.array([r[key] for r in valid])
            ax.scatter(xs,ys,s=1,color=color,alpha=.12,rasterized=True)
            # Means summarize contiguous training updates, never validation points.
            chunks=[(xs[i:i+100].mean(),ys[i:i+100].mean()) for i in range(0,len(xs),100)]
            ax.plot(*zip(*chunks),color=color,label=label)
    for ax,title in zip(axs,['Action FM','Video FM','Teacher alignment (1 - cosine)']):
        ax.set_title(title);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
    axs[0].legend(fontsize=8)
    fig.suptitle('Training losses | dots: every logged update; lines: 100-update means',fontsize=11)
    save(fig,'warm_training_loss')
    success=read(BASE/'closedloop_success_summary.csv')
    categories=read(BASE/'closedloop_by_category.csv')
    groups=['clean','Light Conditions','Background Textures','Sensor Noise','plus']
    names=['Clean','Lighting','Background','Sensor noise','OOD overall']
    fig,ax=plt.subplots(figsize=(9,4))
    x=np.arange(len(groups));width=.24
    for i,(mode,label,color) in enumerate(zip(MODES,LABELS,COLORS)):
        values=[];counts=[]
        for group in groups:
            rows=success if group in ['clean','plus'] else categories
            row=next(r for r in rows if r['mode']==mode and r.get('suite',r.get('category'))==group)
            n=int(row['completed']);s=int(row['successes']);values.append(100*s/n);counts.append(f'{s}/{n}')
        bars=ax.bar(x+(i-1)*width,values,width,color=color,label=label)
        for bar,count in zip(bars,counts):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,count,ha='center',fontsize=8)
    ax.set_xticks(x,names);ax.set_ylim(0,116);ax.set_ylabel('Task success (%)');ax.legend(loc='upper right',fontsize=8)
    ax.set_title('2000-step warm-start | 120 completed development rollouts\nOne seed, all 10 tasks; exposed subset, not full LIBERO-Plus',fontsize=11)
    save(fig,'warm_success_rate')
    pairs=read(BASE/'closedloop_paired_cases.csv');cases=read(BASE/'closedloop_by_case.csv')
    lookup={(x['mode'],x['case_id']):x for x in cases}
    changes=[]
    for p in pairs:
        if p['comparison'] in ['both_success','both_failure']:continue
        case=lookup[(p['method'],p['case_id'])]
        changes.append({**p,'task_index':case['task_index'],'base_task_name':case['base_task_name'],'category':case['category'],'Plus_name':case['Plus_name']})
    (BASE/'evidence/paired_outcome_changes.json').write_text(json.dumps(changes,indent=2)+'\n')
    artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DEST.iterdir() if p.is_file()}
    (BASE/'evidence/completed_figures.json').write_text(json.dumps(dict(status='completed',CPU_only=True,artifacts=artifacts,source_plan_sha256=summary['plan_sha256'],new_rollouts=0),indent=2)+'\n')
    print(json.dumps(dict(figures=str(DEST),paired_changes=changes),indent=2))

if __name__=='__main__':main()
