"""CPU-only post-run loss/coverage summary, preserving every real measurement."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
MODES=['augmentation_only','memory_consistency']
LABELS=['Augmentation only','Augmentation + memory consistency']
COLORS=['#777777','#3182bd']

def main():
    config=json.loads((ROOT/'alignment/v6/storage.json').read_text())
    dest=Path(config['assets_root'])/'generated_data/alignment/v8/figures'
    dest.mkdir(parents=True,exist_ok=True)
    alias=BASE/'figures'
    if alias.is_symlink():assert alias.resolve()==dest.resolve()
    else:assert not alias.exists();alias.symlink_to(dest,target_is_directory=True)
    rows=[];states={};coverage={}
    for mode in MODES:
        out=BASE/'outputs/full_data2000_attempt0'/mode/'seed0'
        states[mode]=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else None
        coverage[mode]=json.loads((out/'coverage.json').read_text()) if (out/'coverage.json').exists() else None
        for p in sorted(out.glob('validation_[0-9]*.json')):
            v=json.loads(p.read_text());rows.append(dict(mode=mode,step=int(p.stem.split('_')[-1]),
                action_loss=v['mean_action_loss'],augmented_action_loss=v['mean_augmented_action_loss'],
                consistency_loss=v['mean_alignment_loss'],windows=v['windows'],episodes=v['episodes'],
                source=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    if rows:
        with (BASE/'training_validation_points.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    complete=all(s and s['status']=='completed' and s['updates_completed']==2000 for s in states.values())
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    keys=['action_loss','augmented_action_loss','consistency_loss']
    titles=['Clean action FM','Augmented action FM','Memory relative MSE']
    fig,axs=plt.subplots(1,3,figsize=(12,3.7))
    for mode,label,color in zip(MODES,LABELS,COLORS):
        selected=[r for r in rows if r['mode']==mode]
        for ax,key,title in zip(axs,keys,titles):
            if selected:ax.plot([r['step'] for r in selected],[r[key] for r in selected],'-o',label=label,color=color)
            ax.set_title(title);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
    axs[0].legend(fontsize=8)
    fig.suptitle('V8 paired development training | '+('completed' if complete else 'partial')+'\n20 fixed validation windows, seed 0; markers are actual measurements',fontsize=11)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(dest/f'validation_loss.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axs=plt.subplots(1,4,figsize=(14,3.7))
    for mode,label,color in zip(MODES,LABELS,COLORS):
        p=BASE/'outputs/full_data2000_attempt0'/mode/'seed0/updates.jsonl'
        updates=[json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
        for ax,key in zip(axs,['clean_action_loss','augmented_action_loss','video_loss','alignment_loss']):
            valid=[r for r in updates if r[key] is not None]
            if not valid:continue
            xs=np.array([r['step'] for r in valid]);ys=np.array([r[key] for r in valid])
            ax.scatter(xs,ys,s=1,color=color,alpha=.12,rasterized=True)
            means=[(xs[i:i+100].mean(),ys[i:i+100].mean()) for i in range(0,len(xs),100)]
            ax.plot(*zip(*means),color=color,label=label)
    for ax,title in zip(axs,['Clean action FM','Augmented action FM','Clean video FM','Memory relative MSE']):
        ax.set_title(title);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
    axs[0].legend(fontsize=7)
    fig.suptitle('V8 training | dots: every logged update; lines: 100-update means',fontsize=11)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(dest/f'training_loss.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    result=dict(status='completed' if complete else 'partial',states=states,coverage=coverage,
        validation_points=len(rows),new_rollouts=0,scope='training/validation only, no robustness claim',
        figure_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file()})
    (BASE/'evidence/training_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# v8 actual training summary','',f'State: {result["status"]}. This is not a closed-loop result.','',
        'Memory MSE is monitored in both arms; its training weight is0 in augmentation_only and0.1 in memory_consistency.',
        'C0 saw libero_all; post-training uses only the frozen LIBERO10 train split and episode-disjoint validation.','',
        '| Model | Committed updates | Latest validation step | Clean validation FM | Augmented validation FM | Memory MSE |',
        '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        found=[r for r in rows if r['mode']==mode];last=found[-1] if found else None
        s=states[mode];updates=s['updates_completed'] if s else 0
        values=[f'{last[k]:.8f}' if last else 'unavailable' for k in keys]
        validation_step=last['step'] if last else 'unavailable'
        lines.append(f'| {mode} | {updates}/2000 | {validation_step} | '+ ' | '.join(values)+' |')
    lines+=['','![Validation](figures/validation_loss.png)','![Training](figures/training_loss.png)',
        '', 'Raw points and exact source hashes: training_validation_points.csv. Different noise draws within a window are not independent demonstrations.']
    (BASE/'training_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=result['status'],validation_points=len(rows))))

if __name__=='__main__':main()
