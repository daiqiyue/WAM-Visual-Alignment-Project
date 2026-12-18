"""CPU-only raw learning curves, with both arms and all actual fixed measurements."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v16.prepare_training import ROOT,BASE,PLAN,MODES,sha,read

def table(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    parser=argparse.ArgumentParser();parser.add_argument('--through',type=int,required=True);args=parser.parse_args()
    plan=read(PLAN);analysis=read(BASE/'monitoring/plan.json')
    assert sha(__file__)==analysis['sources'][str(Path(__file__).resolve().relative_to(ROOT))]
    assert analysis['training_plan_sha256']==plan['identity_sha256'] and args.through in plan['validation_steps']['full'][1:]
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    destination=BASE/'monitoring'/f'actual_{args.through:05d}';assert not destination.exists();destination.mkdir()
    rows=[];samples=[];updates=[];input_hashes={}
    for mode in MODES:
        out=BASE/'outputs'/plan['labels']['full']/mode/'seed0'
        for step in [s for s in plan['validation_steps']['full'] if s<=args.through]:
            path=out/f'validation_{step:05d}.json';value=read(path);input_hashes[str(path)]=sha(path)
            assert value['windows']==20 and value['episodes']==10
            rows.append(dict(model=mode,step=step,**{k:v for k,v in value.items() if k.startswith('mean_')}))
            for row in value['samples']:samples.append(dict(model=mode,step=step,**row))
        log=out/'updates.jsonl';lines=log.read_text().splitlines();assert len(lines)>=args.through
        data=[json.loads(line) for line in lines[:args.through]]
        assert [r['sample'] for r in data]==plan['training_sequence'][:args.through]
        for row in data:
            updates.append(dict(model=mode,**{k:v for k,v in row.items() if not isinstance(v,(dict,list)) and k!='diagnostics'}))
    table(destination/'validation_raw.csv',rows);table(destination/'validation_samples_raw.csv',samples);table(destination/'training_raw.csv',updates)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    storage=read(ROOT/'alignment/v6/storage.json');figures=Path(storage['assets_root'])/'figures/v16_official_memory'/f'actual_{args.through:05d}'
    figures.mkdir(parents=True,exist_ok=False)
    labels={MODES[0]:'Augmentation only',MODES[1]:'Augmentation + memory alignment'}
    plots=[('validation_action_loss',[('mean_action_loss','Clean action FM'),('mean_official_optical_action_loss','Official optical action FM'),('mean_photometric_action_loss','Photometric action FM'),('mean_background_action_loss','Background action FM')]),
           ('validation_alignment_loss',[('mean_official_optical_memory_error','Official optical memory error'),('mean_photometric_memory_error','Photometric memory error'),('mean_background_memory_error','Background memory error'),('mean_video_loss','Clean video FM')])]
    for filename,panels in plots:
        fig,axes=plt.subplots(1,4,figsize=(15,3.7))
        for ax,(field,title) in zip(axes,panels):
            for mode,color in zip(MODES,['#3578b5','#e58b2a']):
                actual=[r for r in rows if r['model']==mode]
                ax.plot([r['step'] for r in actual],[r[field] for r in actual],marker='o',ms=4,color=color,label=labels[mode])
            ax.set_title(title,fontsize=10);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,loc='upper center',ncol=2,frameon=False)
        fig.tight_layout(rect=[0,0,1,.9])
        for extension in ['png','pdf']:fig.savefig(figures/f'{filename}.{extension}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    endpoint={mode:next(r for r in rows if r['model']==mode and r['step']==args.through) for mode in MODES}
    differences={k:100*(endpoint[MODES[1]][k]/endpoint[MODES[0]][k]-1) for k in endpoint[MODES[0]] if k.startswith('mean_') and endpoint[MODES[0]][k] is not None and endpoint[MODES[0]][k]!=0}
    result=dict(status='completed_CPU_analysis_of_actual_fixed_validation',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'],through=args.through,endpoint=endpoint,method_relative_to_control_percent=differences,
        figures=str(figures),validation_file_sha256=input_hashes,raw_measured_points_preserved=True,
        new_GPU_jobs=0,new_policy_rollouts=0,control_success_rate=None,
        interpretation='Fixed20 held-out windows/10 episodes; own moving clean targets, not control success or an external teacher score')
    (destination/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=[f'# v16 实际学习曲线：固定{args.through}步','',result['interpretation'],'',
        '全部既定验证点均保留，CSV含原始点与逐窗口数值，没有插值或按好坏选点。两组同预算，独立C0；memory误差相对自身移动clean目标，不能单独解释为更有用的表示或成功率。',
        '','训练访问重复不是新的独立示范。旧2000步成绩不并入这组5000步的匹配因果比较。',
        '',json.dumps(differences,ensure_ascii=False,indent=2),f'\nFigures: {figures}']
    (destination/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
