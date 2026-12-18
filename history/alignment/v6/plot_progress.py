"""CPU-only measured validation curves; no smoothing or imputed points."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent

def main():
    figures=BASE/'figures';figures.mkdir(exist_ok=True)
    names={'multilayer_baseline':'No alignment','agra_dinov2':'AGRA / DINOv2','agra_theia':'AGRA / Theia'}
    rows=[]
    for mode in names:
        old=BASE/'outputs/full_data500_attempt0'/mode/'seed0'
        paths=list(old.glob('validation_*.json'))
        if mode=='multilayer_baseline':
            paths+=list((BASE/'outputs/adequacy5000_attempt0/multilayer_baseline/seed0').glob('validation_*.json'))
        for path in sorted(paths):
            step=int(path.stem.rsplit('_',1)[1]);metrics=json.loads(path.read_text())
            rows.append(dict(method=mode,step=step,action_loss=metrics['mean_action_loss'],
                             alignment_loss=metrics.get('mean_alignment_loss'),source=str(path)))
    with (figures/'validation_points.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(6.6,3.6),layout='constrained')
    for mode,label in names.items():
        selected=sorted([r for r in rows if r['method']==mode],key=lambda r:r['step'])
        ax.plot([r['step'] for r in selected],[r['action_loss'] for r in selected],marker='o',label=label)
    ax.set(xlabel='Optimizer updates',ylabel='Validation action FM loss',title='Fresh multi-layer action head')
    ax.grid(axis='y',alpha=.18);ax.legend(frameon=False)
    for suffix in ['png','pdf']:fig.savefig(figures/f'validation_action_loss.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7,3.2),layout='constrained',sharey=False)
    for ax,mode in zip(axes,['agra_dinov2','agra_theia']):
        selected=sorted([r for r in rows if r['method']==mode],key=lambda r:r['step'])
        ax.plot([r['step'] for r in selected],[r['alignment_loss'] for r in selected],marker='o')
        ax.set(xlabel='Optimizer updates',ylabel='Validation 1 − cosine',title=names[mode]);ax.grid(axis='y',alpha=.18)
    for suffix in ['png','pdf']:fig.savefig(figures/f'validation_alignment_loss.{suffix}',dpi=180)
    plt.close(fig)
    print(json.dumps(dict(measured_points=len(rows),figures=str(figures.resolve()))))

if __name__=='__main__':main()
