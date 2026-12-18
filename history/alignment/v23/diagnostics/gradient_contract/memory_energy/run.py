"""Post-hoc CPU aggregation of already measured memory gradients, no model calls."""
import argparse
import csv
import datetime
import json
import math
import os
from pathlib import Path
from statistics import median
from v21.common import ROOT,read,sha,checked
from v21.training_common import completed
from v13.orchestration.audit import write_csv

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
REGIONS=['current_external','current_wrist','future_external','future_wrist']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['historical','combined'],required=True);args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=checked(HERE/'plan.json');scientific=checked(BASE/'plan.json');assert plan['gradient_plan_sha256']==scientific['identity_sha256']
    phases=['historical'] if args.phase=='historical' else ['historical','balanced']
    rows=[];window_source={};source_hash={}
    for phase in phases:
        directory=BASE/'outputs'/phase/'attempt0';proof=read(directory/'admission.json')
        assert proof['passed'] and proof['plan_sha256']==scientific['identity_sha256'];completed(proof['CPU_job'])
        source_hash[str(directory/'admission.json')]=sha(directory/'admission.json')
        source_hash[str(directory/'memory_gradients.csv')]=sha(directory/'memory_gradients.csv')
        rows+=list(csv.DictReader((directory/'memory_gradients.csv').open()))
        for model in proof['proofs']:
            path=directory/model/'rows.jsonl';source_hash[str(path)]=sha(path)
            for row in [json.loads(x) for x in path.read_text().splitlines()]:window_source[model,row['sample']]=row
    models=[m['key'] for m in scientific['models'] if args.phase=='combined' or m['key']!='v23_balanced']
    forms=['uniform','global','time_balanced'];branches=['native_support_surface_background','official_external_optical']
    per_window=[];region_rows=[]
    for model in models:
        for chosen in scientific['samples']:
            sample=chosen['sample'];source=window_source[model,sample]
            for form in forms:
                regions={}
                for region in ['all']+REGIONS:
                    part=[r for r in rows if r['model']==model and r['sample']==sample and r['formulation']==form and r['region']==region]
                    assert len(part)==8 and {int(r['memory_index']) for r in part}==set(range(8))
                    a2=sum(float(r['reference_norm'])**2 for r in part)
                    b2=sum(float(r['auxiliary_norm'])**2 for r in part);dot=sum(float(r['dot']) for r in part)
                    regions[region]=dict(reference_energy=a2,auxiliary_energy=b2,dot=dot)
                    region_rows.append(dict(model=model,sample=sample,formulation=form,region=region,augmentation_branch=chosen['actual_augmentation_branch'],
                        reference_squared_norm=a2,auxiliary_squared_norm=b2,dot=dot,
                        cosine=dot/math.sqrt(a2*b2) if a2>0 and b2>0 else None,
                        auxiliary_to_reference_ratio=math.sqrt(b2/a2) if a2>0 else None))
                for key in ['reference_energy','auxiliary_energy','dot']:
                    assert math.isclose(sum(regions[r][key] for r in REGIONS),regions['all'][key],rel_tol=1e-8,abs_tol=1e-20),(model,sample,form,key)
                action_total=regions['all']['reference_energy'];aux_total=regions['all']['auxiliary_energy']
                action_future=sum(regions[r]['reference_energy'] for r in REGIONS if r.startswith('future'))
                aux_future=sum(regions[r]['auxiliary_energy'] for r in REGIONS if r.startswith('future'))
                weights=source['weights'][form]
                numerator=sum(w['future_latent_external']+w['future_latent_wrist'] for w in weights)
                denominator=sum(w[k] for w in weights for k in ['current_external','current_wrist','future_latent_external','future_latent_wrist'])
                per_window.append(dict(model=model,sample=sample,dataset_task_index=chosen['dataset_task_index'],augmentation_branch=chosen['actual_augmentation_branch'],
                    formulation=form,nominal_future_multiplier_mass=numerator/denominator,
                    future_auxiliary_squared_gradient_fraction=aux_future/aux_total if aux_total>0 else None,
                    future_action_squared_gradient_fraction=action_future/action_total if action_total>0 else None,
                    reference='half augmented actionFM at concatenation of eight actual actor memories',
                    auxiliary='lambda0.1 asymmetric relative Memory MSE with detached clean target/weights',
                    depth_vectors_concatenated=8,sampling_windows=1))
    aggregate=[]
    for model in models:
        for branch in branches:
            for form in forms:
                part=[r for r in per_window if r['model']==model and r['augmentation_branch']==branch and r['formulation']==form]
                assert len(part)==10
                fields=['nominal_future_multiplier_mass','future_auxiliary_squared_gradient_fraction','future_action_squared_gradient_fraction']
                value=dict(model=model,augmentation_branch=branch,formulation=form,windows=10)
                for field in fields:
                    available=[r[field] for r in part if r[field] is not None]
                    assert all(0<=v<=1.000001 for v in available)
                    value['available_'+field]=len(available);value['median_'+field]=median(available) if available else None
                aggregate.append(value)
    out=HERE/f'{args.phase}_CPU_{os.environ["SLURM_JOB_ID"]}';out.mkdir(exist_ok=False)
    for name,values in [('per_window.csv',per_window),('per_region.csv',region_rows),('summary.csv',aggregate)]:write_csv(out/name,values)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    destination=Path(read(ROOT/'alignment/v6/storage.json')['assets_root'])/'figures/v23_time_balanced_weighting'/f'memory_energy_{args.phase}_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    series=[('median_nominal_future_multiplier_mass','Nominal future weight','#777777'),
        ('median_future_auxiliary_squared_gradient_fraction','Future auxiliary gradient energy','#d87b2c'),
        ('median_future_action_squared_gradient_fraction','Future action gradient energy','#337bb3')]
    order=[(m,f) for m in models for f in forms]
    labels={'C0':'C0','v21_aug':'BG Aug','v21_uniform':'Uniform model','v22_global':'Global model','v23_balanced':'Balanced model'}
    for ax,branch,title in zip(axes,branches,['Procedural background','Official optical']):
        for j,(field,label,color) in enumerate(series):
            x=[];y=[]
            for i,(model,form) in enumerate(order):
                r=next(r for r in aggregate if r['model']==model and r['augmentation_branch']==branch and r['formulation']==form)
                v=r[field]
                if v is not None and v>0:x.append(i+(j-1)*.15);y.append(100*v)
            ax.scatter(x,y,s=25,color=color,label=label)
        ax.set_xticks(range(len(order)),[labels[m]+' / '+f.replace('time_balanced','time') for m,f in order],rotation=30,ha='right',fontsize=7)
        ax.set_yscale('log');ax.set_ylabel('Median future fraction (%)');ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.spines[['right','top']].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False,fontsize=9)
    fig.supxlabel('Post-hoc CPU summary of fixed10 training windows/branch. Squared gradient norm in concatenated eight-memory inputs.\nThis is not parameter-update share, future information, inference sensitivity or control benefit. Zero/undefined retained in CSV.',fontsize=9)
    for suffix in ['png','pdf']:fig.savefig(destination/f'future_weight_vs_gradient_energy.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    result=dict(state='completed_posthoc_CPU_derived_memory_gradient_summary',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase=args.phase,plan_sha256=plan['identity_sha256'],
        models=models,windows_per_model=20,actual_raw_memory_rows=len(rows),derived_window_rows=len(per_window),derived_region_rows=len(region_rows),
        source_sha256=source_hash,figures=str(destination),output=str(out),summary=aggregate,
        limitations=plan['limitations'],new_GPU_jobs=0,new_optimizer_updates=0,new_rollouts=0,
        AI_image_review='pending actual inspection',human_reviews=0,formal_or_reserved=False,goal_achieved=False)
    with (HERE/f'{args.phase}_result.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    lines=['# 名义future权重与实际memory梯度能量','',plan['limitations'],'',
        '这是对已经实际测量的全部memory梯度作CPU后处理，未新增模型前向或GPU。先在每个窗口内拼接八份memory的梯度，平方范数／dot求和，再对每个支路的10窗口取中位数；不是把8层当8个独立示范。','',
        '| Model | Branch | Formula | Nominal future weight | Future aux gradient energy | Future action gradient energy |','|---|---|---|---:|---:|---:|']
    for r in aggregate:
        values=[r['median_'+field] for field in ['nominal_future_multiplier_mass','future_auxiliary_squared_gradient_fraction','future_action_squared_gradient_fraction']]
        lines.append('| '+r['model']+' | '+r['augmentation_branch']+' | '+r['formulation']+' | '+' | '.join('unavailable' if v is None else f'{100*v:.6g}%' for v in values)+' |')
    lines+=['',f'图：{destination}。原始post-hoc结果：{out}。','实际AI审阅在独立sidecar记录；生成时不自动宣称已查看。当前v23训练与固定评测不改，正式／预留未用。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['summary','source_sha256']},indent=2))

if __name__=='__main__':main()
