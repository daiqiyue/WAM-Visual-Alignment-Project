"""CPU presentation of every fixed validation point, all three training seeds."""
import csv
import argparse
import datetime
import json
import os
from pathlib import Path
from v17.prepare_training import ROOT,BASE,PLAN,MODES,sha,read

def table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    parser=argparse.ArgumentParser();parser.add_argument('--through',type=int,choices=[500,1000,2000,2500,3500],required=True);args=parser.parse_args();through=args.through
    plan=read(PLAN);own=read(BASE/'monitoring/milestones/plan.json')
    assert own['training_plan_sha256']==plan['identity_sha256']
    for name,value in own['sources'].items():assert sha(ROOT/name)==value,name
    for name,value in plan['sources'].items():assert sha(ROOT/name)==value,name
    dest=BASE/'monitoring'/f'actual_{through:05d}';assert not dest.exists();dest.mkdir()
    rows=[];samples=[];updates=[];inputs={};endpoints=[]
    for seed in [0,1,2]:
        parent=ROOT/'alignment/v16' if seed==0 else BASE
        sourceplan=read(parent/'training_plan.json')
        for mode in MODES:
            out=parent/'outputs'/sourceplan['labels']['full']/mode/f'seed{seed}'
            state=read(out/'status.json');assert state['status'] in ['running','completed'] and state['updates_completed']>=through and state['seed']==seed
            import torch
            checkpoint=out/f'step_{through:05d}_locked.pt';payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert payload['step']==through and len(payload['parameters'])==336
            assert all(torch.isfinite(t).all() for t in payload['parameters'].values())
            field='v16_training_plan_sha256' if seed==0 else 'v17_training_plan_sha256'
            assert payload['initialization'][field]==sourceplan['identity_sha256'] and payload['initialization']['seed']==seed and payload['initialization']['mode']==mode
            assert payload['initialization']==read(out/'initialization.json')
            inputs[str(checkpoint)]=sha(checkpoint)
            del payload
            if through in [500,1000,2000,3500]:assert read(out/f'validation{through}_instrumentation.json')['passed']
            for step in [s for s in plan['validation_steps']['full'] if s<=through]:
                path=out/f'validation_{step:05d}.json';value=read(path);inputs[str(path)]=sha(path)
                assert value['windows']==20 and value['episodes']==10
                row=dict(model=mode,training_seed=seed,step=step,**{k:v for k,v in value.items() if k.startswith('mean_')});rows.append(row)
                for sample in value['samples']:samples.append(dict(model=mode,training_seed=seed,step=step,**sample))
                if step==through:endpoints.append(row)
            lines=(out/'updates.jsonl').read_text().splitlines();assert len(lines)>=through
            data=[json.loads(s) for s in lines[:through]]
            assert [r['sample'] for r in data]==plan['training_sequence'][:through]
            for row in data:updates.append(dict(model=mode,training_seed=seed,**{k:v for k,v in row.items() if not isinstance(v,(dict,list)) and k!='diagnostics'}))
    table(dest/'validation_raw.csv',rows);table(dest/'validation_samples_raw.csv',samples);table(dest/'training_raw.csv',updates);table(dest/'endpoint.csv',endpoints)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    storage=read(ROOT/'alignment/v6/storage.json');figures=Path(storage['assets_root'])/'figures/v17_seed_replication'/f'actual_{through:05d}'
    figures.mkdir(parents=True,exist_ok=False)
    labels={MODES[0]:'Augmentation only',MODES[1]:'+ Memory alignment'}
    panels=[('validation_action_loss',[('mean_action_loss','Clean action FM'),('mean_official_optical_action_loss','Official optical action FM'),('mean_photometric_action_loss','Photometric action FM'),('mean_background_action_loss','Background action FM')]),
        ('validation_alignment_loss',[('mean_official_optical_memory_error','Official optical memory error'),('mean_photometric_memory_error','Photometric memory error'),('mean_background_memory_error','Background memory error'),('mean_video_loss','Clean video FM')])]
    for filename,fields in panels:
        fig,axes=plt.subplots(3,4,figsize=(15,9))
        for seed in [0,1,2]:
            for ax,(field,title) in zip(axes[seed],fields):
                for mode,color in zip(MODES,['#3578b5','#e58b2a']):
                    actual=[r for r in rows if r['training_seed']==seed and r['model']==mode]
                    ax.plot([r['step'] for r in actual],[r[field] for r in actual],marker='o',ms=4,color=color,label=labels[mode])
                ax.set_title(f'Seed {seed}: {title}',fontsize=10);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        handles,names=axes[0,0].get_legend_handles_labels();fig.legend(handles,names,loc='upper center',ncol=2,frameon=False)
        fig.tight_layout(rect=[0,0,1,.95])
        for extension in ['png','pdf']:fig.savefig(figures/f'{filename}.{extension}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    result=dict(status='completed_CPU_all_three_seed_actual_milestone_curves',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'],through=through,seeds=[0,1,2],reused_seed0=True,raw_validation_rows=len(rows),endpoint=endpoints,
        figures=str(figures),validation_file_sha256=inputs,raw_measured_points_preserved=True,new_GPU_jobs=0,new_policy_rollouts=0,
        human_reviews=0,AI_visual_review='pending actual inspection',interpretation='Same20 held-out windows/10 episodes and same moving-student target definition; loss is not control success, convergence or unseen-family evidence')
    (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['validation_file_sha256','endpoint']},indent=2))
if __name__=='__main__':main()
