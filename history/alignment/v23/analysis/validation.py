"""All ten admitted142 metrics, micro and macro, no metric selection or GPU work."""
import json
import os
from pathlib import Path
from .common import HERE,BASE,ROOT,ORDER,LABELS,read,sha,gate,completed
from v20.retry1.diagnostics.all_case_videos.extract import write_csv


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    plan=gate();directory=BASE/'validation71';admission=read(directory/'admission.json')
    assert admission['passed'] and admission['windows']==142 and admission['episodes']==71
    completed(admission['CPU_job'])
    protocol=read(directory/'offline_plan.json');assert protocol['identity_sha256']==plan['validation142_plan_sha256']
    endpoints={'balanced_memory':admission};sources=[directory/'admission.json']
    for row in protocol['read_only_controls']:
        value=read(row['admission']);assert value['passed'] and value['windows']==142 and value['episodes']==71
        completed(value['CPU_job']);endpoints[row['setting']]=value;sources.append(Path(row['admission']))
    raw=[]
    for setting in ORDER:
        for metric in protocol['reported_metrics']:
            row=next(r for r in endpoints[setting]['aggregates'] if r['metric']==metric)
            raw.append(dict(setting=setting,metric=metric,window_micro_mean=row['window_micro_mean'],
                equal10_dataset_task_macro_mean=row['equal10_dataset_task_macro_mean']))
    contrasts=[]
    for control in ORDER[:2]:
        for metric in protocol['reported_metrics']:
            a=next(r for r in raw if r['setting']==control and r['metric']==metric)
            b=next(r for r in raw if r['setting']=='balanced_memory' and r['metric']==metric)
            for aggregation in ['window_micro_mean','equal10_dataset_task_macro_mean']:
                contrasts.append(dict(control=control,method='balanced_memory',metric=metric,aggregation=aggregation,
                    control_value=a[aggregation],balanced_value=b[aggregation],
                    change_percent=100*(b[aggregation]/a[aggregation]-1) if a[aggregation] else None))
    write_csv(HERE/'validation142_endpoints.csv',raw);write_csv(HERE/'validation142_contrasts.csv',contrasts)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    destination=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v23_time_balanced_weighting'/f'validation142_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(parents=True,exist_ok=False)
    short=['Clean action','Photometric action','Official optical action','Background action','Future video',
           'Own moving Memory','Fixed C0: clean','Fixed C0: photometric','Fixed C0: optical','Fixed C0: background']
    metrics=protocol['reported_metrics']
    for start,stop,title,name in [(0,5,'Action and video flow matching','action_video'),(5,10,'Representation diagnostics','representation')]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for ax,aggregation,caption in zip(axes,['window_micro_mean','equal10_dataset_task_macro_mean'],['142-window micro','10-task macro']):
            y=np.arange(stop-start)
            for i,(control,label,color) in enumerate(zip(ORDER[:2],LABELS[:2],['#979797','#447da6'])):
                values=[next(r['change_percent'] for r in contrasts if r['control']==control and r['metric']==metric and r['aggregation']==aggregation) for metric in metrics[start:stop]]
                bars=ax.barh(y+(i-.5)*.32,values,.32,label='vs '+label,color=color)
                ax.bar_label(bars,labels=[f'{v:+.2f}%' for v in values],padding=3,fontsize=8)
            ax.axvline(0,color='black',lw=.8);ax.set_yticks(y,short[start:stop]);ax.invert_yaxis()
            ax.set_title(caption);ax.set_xlabel('Relative loss change (%)');ax.margins(x=.25);ax.spines[['top','right']].set_visible(False)
        fig.suptitle(f'Fixed5,000 endpoint: {title}',fontsize=12,y=1.07)
        fig.legend(*axes[0].get_legend_handles_labels(),fontsize=8,loc='outside upper center',ncol=2)
        fig.supxlabel('142 windows / 71 post-training validation episodes. Negative = lower error; this is not a success rate.\nOwn Memory targets differ by model; fixed C0 is a separate common diagnostic.',fontsize=9)
        for suffix in ['png','pdf']:fig.savefig(destination/f'{name}.{suffix}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    result=dict(state='completed_CPU_all142_endpoint_metric_plots',CPU_job=os.environ['SLURM_JOB_ID'],
        analysis_plan_sha256=plan['identity_sha256'],validation142_plan_sha256=protocol['identity_sha256'],
        new_endpoint_GPU_job=admission['GPU_job'],windows=142,episodes=71,metrics=10,aggregations=2,endpoint_rows=len(raw),contrasts=len(contrasts),
        input_admission_sha256={str(p):sha(p) for p in sources},figures=str(destination),new_GPU_jobs=0,new_rollouts=0,
        AI_image_review='pending actual inspection',human_reviews=0,formal_or_reserved=False,goal_achieved=False)
    with (HERE/'validation_plots.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
