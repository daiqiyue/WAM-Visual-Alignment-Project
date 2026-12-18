"""CPU reporting of completed fixed checkpoints; preserves raw diagnostic data."""
import csv
import datetime
import json
import os
from pathlib import Path
import hashlib
import subprocess
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    analysis=json.loads((HERE/'analysis_plan.json').read_text());assert sha(__file__)==analysis['source_sha256']
    assert sha(HERE/'summary.json')==analysis['GPU_summary_sha256']
    d=json.loads((HERE/'summary.json').read_text());assert d['status']=='completed_fixed_existing_checkpoint_feature_drift' and d['every_original_scalar_exact'] and d['matched_original_scalar_checks']==240
    assert sha(d['measurements_path'])==d['measurements_sha256']
    rows=d['summary'];modes=['native_official_aug','native_official_memory']
    def get(mode,step,branch,region='all'):return next(r for r in rows if r['model']==mode and r['step']==step and r['branch']==branch and r['region']==region)
    findings=[]
    for branch in ['official_optical','background']:
        A=get(modes[0],5000,branch);B=get(modes[1],5000,branch)
        findings.append(dict(branch=branch,own_clean_error_relative_percent=100*(B['own_clean_relative_MSE']/A['own_clean_relative_MSE']-1),
            fixed_C0_error_relative_percent=100*(B['C0_clean_relative_MSE']/A['C0_clean_relative_MSE']-1),
            baseline_C0_cosine=A['C0_clean_token_cosine'],method_C0_cosine=B['C0_clean_token_cosine']))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    store=json.loads((ROOT/'alignment/v6/storage.json').read_text());figs=Path(store['assets_root'])/'figures/v17_feature_drift/analysis_attempt0';figs.mkdir(parents=True,exist_ok=False)
    panels=[('target_reference_comparison',[
        ('official_optical','own_clean_relative_MSE','Optical: own-clean error',1),('official_optical','C0_clean_relative_MSE','Optical: fixed-C0 error',1),('clean','C0_clean_relative_MSE','Clean: drift from C0',1),
        ('background','own_clean_relative_MSE','Background: own-clean error',1),('background','C0_clean_relative_MSE','Background: fixed-C0 error',1),('clean','C0_clean_token_cosine','Clean: cosine with C0',1)]),
        ('representation_magnitude',[
        ('clean','memory_to_C0_RMS_ratio','Clean: RMS / C0 RMS',1),('official_optical','memory_to_C0_RMS_ratio','Optical: RMS / C0 RMS',1),('background','memory_to_C0_RMS_ratio','Background: RMS / C0 RMS',1),
        ('clean','actual_residual_to_H17_RMS_ratio','Clean: residual / H17 (%)',100),('official_optical','actual_residual_to_H17_RMS_ratio','Optical: residual / H17 (%)',100),('clean','actual_memory_elements_different_from_H17','Clean: changed elements (%)',100)])]
    for filename,specs in panels:
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        for ax,(branch,field,title,scale) in zip(axes.flat,specs):
            for mode,label,color in zip(modes,['Augmentation only','+ Memory alignment'],['#3578b5','#e58b2a']):
                steps=[0,1000,5000];values=[scale*get(mode,s,branch)[field] for s in steps]
                ax.plot(steps,values,marker='o',color=color,label=label)
            ax.set_title(title,fontsize=11);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False)
        fig.text(.5,.005,'Existing seed 0; 20 fixed validation windows / 10 episodes. Actual 0/1000/5000 points; diagnostics, not control success.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.035,1,.93])
        for ext in ['png','pdf']:fig.savefig(figs/f'{filename}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    with (HERE/'all_regions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    raw=subprocess.check_output(['sacct','-j',d['GPU_job'],'-n','-P','--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
    job=next(line.split('|') for line in raw.splitlines() if line.split('|')[0]==d['GPU_job']);assert job[1]=='COMPLETED'
    result=dict(status='completed_CPU_feature_drift_analysis',CPU_job=os.environ['SLURM_JOB_ID'],GPU_job=d['GPU_job'],allocated_diagnostic_GPU_seconds=int(job[2]),
        own_vs_C0_reference_comparison=findings,clean_5000=[get(m,5000,'clean') for m in modes],figures=str(figs),
        extra_training=0,extra_rollouts=0,human_reviews=0,AI_plot_review='pending actual visual inspection',
        interpretation='Moving-reference fit and fixed-C0 similarity improve by different amounts. Clean drift is larger under alignment but remains close in cosine; no collapse/scale-only explanation or causal clean failure is established. Residuals are small and numerically present. Complete current replication before any new loss ablation.')
    target=HERE/'analysis_summary.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
