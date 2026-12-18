"""Plot the measured loss trajectories; CPU-only, no checkpoint/model execution."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).resolve().parent
COLORS=['#386CB0','#DF7F26','#30915A']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    source=ROOT/'alignment/v5/learning/svam_measured_points.csv'
    sources={str(source.relative_to(ROOT)):sha(source)}
    with source.open(newline='') as stream:distill=list(csv.DictReader(stream))
    points=[]
    for r in distill:
        points.append({'method':'svam_cosmos','stage':'distillation','metric':'semantic_MSE_plus_geometry_MSE_T0_T4',
            'seed':int(r['seed']),'step':int(r['step']),'split':r['split'],
            'loss':float(r['semantic_mse'])+float(r['geometry_mse']),'windows':int(r['fixed_cases'])})
    gate_path=ROOT/'formal_training_complete_v3.json'
    sources[str(gate_path.relative_to(ROOT))]=sha(gate_path)
    gate=json.loads(gate_path.read_text())
    for model in gate['models']:
        if model['mode'] not in ['svam_cosmos','agra_cosmos']:continue
        folder=(ROOT/model['checkpoint']).parent
        for path in sorted(folder.glob('validation_*.json')):
            sources[str(path.relative_to(ROOT))]=sha(path)
            data=json.loads(path.read_text());step=int(path.stem.split('_')[-1])
            assert data['windows']==142 and len(data['samples'])==142
            common={'method':model['mode'],'stage':'policy_adaptation','seed':model['training_seed'],
                    'step':step,'split':'validation','windows':142}
            points.append({**common,'metric':'action_flow_matching','loss':data['mean_action_loss']})
            if model['mode']=='agra_cosmos':
                points.append({**common,'metric':'alignment_one_minus_cosine_unweighted',
                    'loss':statistics.mean(r['alignment_loss'] for r in data['samples'])})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axs=plt.subplots(2,2,figsize=(16,9),facecolor='white')
    specs=[('svam_cosmos','semantic_MSE_plus_geometry_MSE_T0_T4','S-VAM: distillation','Semantic MSE + geometry MSE',8000),
           ('svam_cosmos','action_flow_matching','S-VAM: action validation','Action flow-matching loss',5000),
           ('agra_cosmos','alignment_one_minus_cosine_unweighted','AGRA: alignment validation','1 - cosine similarity (unweighted)',5000),
           ('agra_cosmos','action_flow_matching','AGRA: action validation','Action flow-matching loss',5000)]
    final={}
    for ax,(method,metric,title,ylabel,last) in zip(axs.flat,specs):
        own=[r for r in points if r['method']==method and r['metric']==metric]
        for seed,color in enumerate(COLORS):
            for split,style,alpha in [('train','--',.5),('validation','-',1.)]:
                rows=sorted([r for r in own if r['seed']==seed and r['split']==split],key=lambda r:r['step'])
                if rows:ax.plot([r['step'] for r in rows],[r['loss'] for r in rows],
                    color=color,linestyle=style,alpha=alpha,marker='o',markersize=4,linewidth=1.8)
        end=[r['loss'] for r in own if r['split']=='validation' and r['step']==last]
        assert len(end)==3
        mean=statistics.mean(end);final[method+'/'+metric]={'step':last,'validation_mean':mean,'seed_values':end}
        decimals=6 if metric=='action_flow_matching' else 4
        ax.text(.97,.12 if metric=='action_flow_matching' else .9,
                f'Final validation mean: {mean:.{decimals}f}',transform=ax.transAxes,
                ha='right',va='bottom' if metric=='action_flow_matching' else 'top',fontsize=12,
                bbox=dict(facecolor='white',edgecolor='#E0E5EB',boxstyle='round,pad=.45'))
        ax.set_title(title,fontsize=17,pad=12)
        ax.set_ylabel(ylabel,fontsize=12)
        ax.set_xlabel('Decoupler updates' if last==8000 else 'Policy updates',fontsize=12)
        ax.set_xlim(-last*.015,last*1.025)
        ax.set_xticks([0,2000,4000,6000,8000] if last==8000 else [0,1000,2500,5000])
        ax.set_ylim(bottom=0)
        if metric=='action_flow_matching':ax.set_ylim(0,.0052)
        ax.grid(color='#E4E8ED',linewidth=.7)
        ax.spines[['top','right']].set_visible(False)
    handles=[Line2D([0],[0],color=c,label=f'Seed {i}') for i,c in enumerate(COLORS)]
    handles.extend([Line2D([0],[0],color='#354354',linestyle='-',marker='o',markersize=4,label='Validation'),
                    Line2D([0],[0],color='#354354',linestyle='--',label='Train probe (distillation only)')])
    fig.text(.065,.952,'Loss Curves',fontsize=25,fontweight='bold',color='#202B3A')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.925),ncol=5,frameon=False,fontsize=12)
    fig.text(.065,.055,'Saved measurements only; no smoothing. Distillation: 30-clip probes; policy validation: 142 windows / 71 episodes.',fontsize=11,color='#596573')
    fig.text(.065,.029,'Loss scales differ across objectives. AGRA alignment weight = 0.1; the plotted alignment loss is unweighted.',fontsize=11,color='#596573')
    fig.subplots_adjust(left=.07,right=.97,bottom=.15,top=.82,wspace=.27,hspace=.58)
    stem='svam_agra_loss_progress'
    for suffix in ['png','svg','pdf']:fig.savefig(OUT/f'{stem}.{suffix}',dpi=220,facecolor='white')
    plt.close(fig)
    with (OUT/f'{stem}_measured_points.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,list(points[0]));writer.writeheader();writer.writerows(points)
    assert sources=={name:sha(ROOT/name) for name in sources}
    (OUT/f'{stem}_provenance.json').write_text(json.dumps({'input_sha256':sources,'final_values':final,
        'raw_points':len(points),'new_training_updates':0,'new_GPU_inference':False,
        'not_measured':['policy-validation video flow-matching loss'],
        'S_VAM_policy_stage_alignment':'not computed; frozen decouplers, not plotted as zero loss',
        'missing_seed0_distillation_step1500':'not imputed','lines':'visual guides joining measured markers'},indent=2)+'\n')
    print(json.dumps(final,indent=2));print(OUT/f'{stem}.png')

if __name__=='__main__':main()
