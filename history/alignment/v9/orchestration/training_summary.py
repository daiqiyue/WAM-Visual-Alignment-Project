"""CPU plots of actual v9 committed updates; no smoke/history pooling."""
import collections
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
MODES=['augmentation_only','memory_consistency']
LABELS=['Coverage augmentation only','Coverage + memory consistency']
COLORS=['#888888','#3182bd']


def main():
    plan=json.loads((BASE/'evidence/pilot2000_plan.json').read_text())
    storage=json.loads((ROOT/'alignment/v6/storage.json').read_text())
    dest=Path(storage['assets_root'])/'generated_data/alignment/v9/figures';dest.mkdir(parents=True,exist_ok=True)
    alias=BASE/'figures'
    if alias.is_symlink():assert alias.resolve()==dest
    else:assert not alias.exists();alias.symlink_to(dest,target_is_directory=True)
    measured=[];updates={};states={};sources={};coverage={}
    for mode in MODES:
        folder=BASE/'outputs'/plan['labels']['full']/mode/'seed0'
        path=folder/'status.json';states[mode]=json.loads(path.read_text()) if path.exists() else None
        path=folder/'updates.jsonl';blob=path.read_bytes() if path.exists() else b''
        sources[str(path)]=hashlib.sha256(blob).hexdigest();lines=blob.splitlines(keepends=True)
        rows=[json.loads(line) for line in lines if line.endswith(b'\n')]
        assert [r['step'] for r in rows]==list(range(1,len(rows)+1));updates[mode]=rows
        coverage[mode]=dict(committed_updates=len(rows),distinct_episodes=len({r['episode_index'] for r in rows}),
            distinct_windows=len({r['sample'] for r in rows}),
            augmentation_counts=dict(collections.Counter(r['augmentation'].get('family','original_v8') for r in rows)),
            video_FM_updates=sum(r['video_loss'] is not None for r in rows),
            incomplete_last_log_line_ignored=bool(lines and not lines[-1].endswith(b'\n')))
        for path in sorted(folder.glob('validation_[0-9]*.json')):
            raw=path.read_bytes();value=json.loads(raw);sources[str(path)]=hashlib.sha256(raw).hexdigest()
            measured.append(dict(mode=mode,step=int(path.stem.split('_')[-1]),action_loss=value['mean_action_loss'],
                augmented_action_loss=value['mean_augmented_action_loss'],alignment_loss=value['mean_alignment_loss'],
                windows=value['windows'],episodes=value['episodes'],source=str(path)))
    measured.sort(key=lambda r:(r['mode'],r['step']))
    assert measured,'No actual validation measurement exists yet'
    complete=all(s and s['status']=='completed' and s['updates_completed']==2000 for s in states.values())
    with (BASE/'training_validation_points.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(measured[0]));writer.writeheader();writer.writerows(measured)
    suffix='completed2000' if complete else 'partial_'+'_'.join(str(coverage[m]['committed_updates']) for m in MODES)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    figures=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:
            path=dest/f'{name}_{suffix}.{ext}'
            assert not path.exists(),'Preserve earlier snapshots; do not repeat the same report label'
            fig.savefig(path,dpi=180,bbox_inches='tight');figures.append(str(path))
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for mode,label,color in zip(MODES,LABELS,COLORS):
        rows=[r for r in measured if r['mode']==mode]
        for ax,key,title in zip(axes,['action_loss','augmented_action_loss','alignment_loss'],
                                ['Clean action FM','New-recipe augmented action FM','Memory relative MSE']):
            ax.plot([r['step'] for r in rows],[r[key] for r in rows],'-o',label=label,color=color)
            ax.set_title(title);ax.set_xlabel('Committed updates');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('v9 | '+('model components complete' if complete else 'partial')+
                '\n20 fixed episode-disjoint validation windows; actual markers only; not Plus success',fontsize=11)
    save(fig,'validation_loss')
    fig,axes=plt.subplots(1,4,figsize=(14,3.8))
    for mode,label,color in zip(MODES,LABELS,COLORS):
        for ax,key in zip(axes,['clean_action_loss','augmented_action_loss','video_loss','alignment_loss']):
            rows=[r for r in updates[mode] if r[key] is not None]
            if not rows:continue
            xs=np.array([r['step'] for r in rows]);ys=np.array([r[key] for r in rows])
            ax.scatter(xs,ys,s=1,alpha=.12,color=color,rasterized=True)
            points=[(xs[i:i+100].mean(),ys[i:i+100].mean()) for i in range(0,len(xs),100)]
            ax.plot(*zip(*points),color=color,label=label)
    for ax,title in zip(axes,['Clean action FM','New-recipe augmented action FM','Clean video FM','Memory relative MSE']):
        ax.set_title(title);ax.set_xlabel('Committed updates');ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);fig.suptitle('Actual training dots +100-observation means; smoke excluded',fontsize=11)
    save(fig,'training_loss')
    evidence=dict(status='completed_model_components' if complete else 'partial',states=states,
        actual_training_coverage=coverage,validation_measurements=len(measured),source_read_sha256=sources,
        no_smoke_or_v8_updates_pooled=True,new_GPU_computation=False,new_rollouts=0,figures=figures)
    (BASE/'evidence/training_summary.json').write_text(json.dumps(evidence,indent=2)+'\n')
    text='# v9 measured learning progress\n\n'
    text+=f'State:{evidence["status"]}; scheduler completion is separate. No control success rate.\n\n'
    text+='|Model|Step|Clean FM|New-recipe augmented FM|Memory MSE|\n|---|---:|---:|---:|---:|\n'
    for r in measured:text+=f'|{r["mode"]}|{r["step"]}|{r["action_loss"]:.8f}|{r["augmented_action_loss"]:.8f}|{r["alignment_loss"]:.8f}|\n'
    text+='\nAll points measured. New-recipe augmented metrics are not directly ranked against the old augmentation distribution. Memory uses each model\'s own detached clean-student target, not a frozen semantic teacher. Repeated windows/noise are not independent demonstrations. No convergence or robustness claim from loss.\n'
    (BASE/'learning_progress.md').write_text(text)
    print(json.dumps(dict(status=evidence['status'],coverage=coverage,validation_measurements=len(measured))))


if __name__=='__main__':main()
