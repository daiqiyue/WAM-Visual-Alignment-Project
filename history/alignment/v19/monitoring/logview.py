"""CPU-only supplementary view; all raw points and the original plots stay intact."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules
    plan=json.loads((BASE/'logview_plan.json').read_text())
    for path,expected in plan['sources'].items():assert sha(path)==expected,path
    with Path(plan['raw']).open() as stream:raw=list(csv.DictReader(stream))
    with Path(plan['bins']).open() as stream:bins=list(csv.DictReader(stream))
    assert len(raw)==15000 and len(bins)==150
    target=Path(plan['figures']);target.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    settings=['Memory','Theia 1.74','Theia 0.174'];colors=['#df9c39','#ae6aa5','#4b8d9a']
    for axis,field,title in zip(axes,['clean_action_loss','grad_norm'],['Clean action FM','Global norm before clipping']):
        for setting,color in zip(settings,colors):
            rows=[r for r in raw if r['setting']==setting];means=[r for r in bins if r['setting']==setting]
            assert len(rows)==5000 and all(float(r[field])>0 for r in rows)
            axis.scatter([int(r['step']) for r in rows],[float(r[field]) for r in rows],s=2,alpha=.06,color=color,rasterized=True)
            axis.plot([int(r['step']) for r in means],[float(r[field]) for r in means],color=color,label=setting)
        axis.set_yscale('log');axis.set_title(title);axis.set_xlabel('Optimizer updates');axis.grid(alpha=.15)
    axes[1].axhline(1,color='black',linestyle=':',linewidth=1)
    axes[0].legend(frameon=False)
    fig.suptitle('All raw points +100-update means; logarithmic y axes')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(target/f'training_logview.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    record=dict(state='completed_CPU_supplementary_logview',checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                raw_rows=15000,new_updates=5000,reused_updates=10000,figures=str(target),all_raw_points_retained=True,
                original_linear_plots_unchanged=True,CPU_kind='local lightweight plotting; CUDA disabled and Torch not imported',
                new_GPU_jobs=0,new_validation_computation=0,new_rollouts=0,AI_image_review='pending actual inspection',human_reviews=0)
    with (BASE/'logview_summary.json').open('x') as stream:stream.write(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
