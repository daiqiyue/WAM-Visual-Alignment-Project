"""Redraw frozen1050 raw points on simple zero-based linear axes."""
import csv
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v24.common import HERE as BASE, ROOT, read, sha

HERE=Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan=read(HERE/'plan.json')
    for p,value in plan['sources_sha256'].items():assert sha(ROOT/p)==value,p
    original=Path(plan['frozen_prefix_directory']);raw=(original/'training_prefix.jsonl').read_bytes()
    rows=[json.loads(line) for line in raw.splitlines()];assert len(rows)==1050
    assets=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v24_matched_velocity_consistency'/f'partial_layout1_CPU_{os.environ["SLURM_JOB_ID"]}'
    assets.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    x=np.arange(1,1051)
    for ax,(key,title) in zip(axes.flat,[('action_loss','Action FM'),('video_loss','Video FM'),
                      ('alignment_loss','Moving-target Memory MSE'),('velocity_consistency_loss','Moving-target velocity MSE')]):
        y=np.asarray([r[key] if r[key] is not None else np.nan for r in rows],dtype=float)
        assert np.all(y[np.isfinite(y)]>=0)
        smooth=[]
        for i in range(1050):
            part=y[max(0,i-99):i+1];valid=part[np.isfinite(part)]
            smooth.append(float(valid.mean()) if len(valid) else np.nan)
        ax.plot(x,y,lw=.5,alpha=.25,label='All raw points');ax.plot(x,smooth,lw=1.3,label='Mean of up to 100 updates')
        ax.set(title=title,xlabel='Optimizer updates',ylabel='Training loss',ylim=(0,float(np.nanmax(y))*1.06));ax.grid(alpha=.2)
    h,l=axes.flat[0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=2,frameon=False)
    fig.supxlabel('Same1050 raw points; linear axes start at zero. All outliers retained. Smoothing is descriptive only.',fontsize=9)
    files=[]
    for ext in ['png','pdf']:
        p=assets/f'training_raw_and_smooth.{ext}';fig.savefig(p,dpi=180,bbox_inches='tight');files.append(str(p))
    plt.close(fig)
    target=HERE/f'CPU_{os.environ["SLURM_JOB_ID"]}';target.mkdir(exist_ok=False)
    for name in ['training_prefix.jsonl','training_all_raw.csv']:
        (target/name).write_bytes((original/name).read_bytes());assert sha(target/name)==sha(original/name)
    (target/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    result=dict(state='CPU_layout_revision_generated_not_AI_viewed',CPU_job=os.environ['SLURM_JOB_ID'],
        old_data_byte_exact=True,raw_training_points=1050,original_artifacts_preserved=True,
        original_report=str(original),output=str(target),figures=files,figure_sha256={p:sha(p) for p in files},
        changes='Linear y axes with zero lower bounds and full raw maxima; no data or smoothing changes',
        new_GPU_jobs=0,new_rollouts=0,human_reviews=0,goal_achieved=False)
    (target/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'completed.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
