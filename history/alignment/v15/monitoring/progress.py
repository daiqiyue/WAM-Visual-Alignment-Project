"""CPU report of measured four-cell validation and exact matched training coverage."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v15.prepare_training import ROOT,BASE,PARENT,PLAN,MODES,sha,read
from v15.evaluation.common import protocol


def dump_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);parser.add_argument('--minimum-step',type=int,required=True);args=parser.parse_args()
    assert args.label.replace('_','').isalnum() and args.minimum_step in [500,1000,2000]
    plan=protocol();monitor_config=read(Path(__file__).with_name('plan.json'))
    assert monitor_config['training_plan_sha256']==plan['identity_sha256']
    for name,expected in monitor_config['sources'].items():assert sha(ROOT/name)==expected,name
    out=Path(__file__).parent/args.label;assert not out.exists();out.mkdir()
    newmode=MODES[0];modes=['native_photometric','native_background_aug','native_background_readout',newmode]
    labels=['Photometric','Background','Background + Readout','Photometric + Readout']
    colors=['#555555','#c58e47','#9467bd','#2474b5']
    metrics=['mean_action_loss','mean_photometric_action_loss','mean_background_action_loss','mean_video_loss',
             'mean_photometric_readout_error','mean_background_readout_error']
    records={};updates={};source_hashes={};common_samples=None
    for mode in modes:
        folder=(BASE if mode==newmode else PARENT)/'outputs/native2000_attempt0'/mode/'seed0'
        records[mode]=[]
        for path in sorted(folder.glob('validation_[0-9][0-9][0-9][0-9][0-9].json')):
            value=read(path);step=int(path.stem.split('_')[-1]);assert step in [0,500,1000,2000]
            samples=[row['sample'] for row in value['samples']]
            if common_samples is None:common_samples=samples
            assert samples==common_samples and len(samples)==20
            row=dict(model=mode,step=step,**{key:value[key] for key in metrics})
            assert all(np.isfinite(row[key]) for key in metrics)
            records[mode].append(row);source_hashes[str(path)]=sha(path)
        path=folder/'updates.jsonl';raw=path.read_bytes()
        # A running append can be observed before its final newline. Count only
        # complete committed JSONL records; never manufacture a partial row.
        raw=raw[:raw.rfind(b'\n')+1];lines=raw.decode().splitlines()
        updates[mode]=[json.loads(line) for line in lines]
        # Snapshot the exact bytes already read even while a running job appends.
        import hashlib
        source_hashes[str(path)]=hashlib.sha256(raw).hexdigest()
    assert args.minimum_step in [row['step'] for row in records[newmode]]
    assert records[newmode][0]==dict(records[modes[0]][0],model=newmode)
    current=updates[newmode];window_plan=read(PARENT/'paired_data/plan.json');sequence=window_plan['sequence']['train']
    assert [r['sample'] for r in current]==sequence[:len(current)]
    assert all(r['alignment_weight']==.1 and not r['augmentation']['background_texture'] and not r['augmentation']['uses_future'] for r in current)
    smoke=BASE/'outputs/smoke16_attempt0'/newmode/'seed0/updates.jsonl'
    prefix=[json.loads(line) for line in smoke.read_text().splitlines()]
    fields=['sample','action_loss','clean_action_loss','augmented_action_loss','alignment_loss','video_loss','grad_norm','augmentation','alignment_weight']
    assert len(current)>=16 and all(all(current[i][key]==prefix[i][key] for key in fields) for i in range(16))
    if args.minimum_step==2000:
        admission=read(BASE/f'full_{newmode}_admission.json');assert admission['passed'] and admission['plan_sha256']==plan['identity_sha256']
        assert len(current)==2000
    validation=[row for mode in modes for row in records[mode]];dump_csv(out/'validation_actual_points.csv',validation)
    train_fields=['step','sample','episode_index','task_index','clean_action_loss','augmented_action_loss','alignment_loss','alignment_weight','video_loss','seconds','peak_allocated_bytes']
    dump_csv(out/'new_branch_training_actual_rows.csv',[{key:row[key] for key in train_fields} for row in current])
    storage=read(ROOT/'alignment/v6/storage.json');figures=Path(storage['assets_root'])/'figures/v15_photometric_readout'/args.label
    assert not figures.exists();figures.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(10,6.8))
    titles=['Clean action FM','Photometric action FM','Background action FM','Original video FM']
    for axis,key,title in zip(axes.flat,metrics[:4],titles):
        for mode,label,color in zip(modes,labels,colors):
            rows=records[mode];axis.plot([r['step'] for r in rows],[r[key] for r in rows],marker='o',markersize=4,label=label,color=color,linewidth=1.8)
        axis.set_title(title);axis.set_xlabel('Optimizer updates');axis.set_ylabel('Validation loss');axis.set_xticks([0,500,1000,2000]);axis.grid(alpha=.18)
    handles,names=axes.flat[0].get_legend_handles_labels();fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,.955),ncol=2,frameon=False)
    fig.suptitle('Native-domain matched validation: measured points only',y=.995,fontsize=13)
    fig.text(.5,.012,'20 fixed validation windows / 10 held-out episodes. Loss improvements do not establish control robustness.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.86])
    for suffix in ['png','pdf']:fig.savefig(figures/f'validation_losses.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.9))
    for axis,key,title in zip(axes,metrics[4:],['Photometric readout relative MSE','Background readout relative MSE']):
        for mode,label,color in zip(modes,labels,colors):
            rows=records[mode];axis.plot([r['step'] for r in rows],[r[key] for r in rows],marker='o',markersize=4,label=label,color=color)
        axis.set_title(title);axis.set_xlabel('Optimizer updates');axis.set_ylabel('Own-clean readout error');axis.set_xticks([0,500,1000,2000]);axis.grid(alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.text(.5,.015,'Targets are each model own moving detached clean readouts; this is not a common fixed-teacher representation score.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.83])
    for suffix in ['png','pdf']:fig.savefig(figures/f'readout_validation.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6.5))
    for axis,key,title in zip(axes.flat,['clean_action_loss','augmented_action_loss','alignment_loss','video_loss'],
        ['Clean action FM','Photometric action FM','Photometric readout relative MSE','Original video FM']):
        pairs=[(r['step'],r[key]) for r in current if r[key] is not None];x=np.asarray([r[0] for r in pairs]);y=np.asarray([r[1] for r in pairs])
        axis.plot(x,y,color=colors[-1],alpha=.24,linewidth=.7,label='Raw measured window')
        if len(y)>=100:axis.plot(x[99:],np.convolve(y,np.ones(100)/100,mode='valid'),color=colors[-1],linewidth=1.8,label='100 measured-window mean')
        axis.set_title(title);axis.set_xlabel('Optimizer updates');axis.set_ylabel('Loss');axis.grid(alpha=.18)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.955),ncol=2,frameon=False)
    fig.suptitle('Photometric + Readout: actual training rows',y=.995,fontsize=13)
    fig.tight_layout(rect=[0,0,1,.90])
    for suffix in ['png','pdf']:fig.savefig(figures/f'training_losses.{suffix}',dpi=180)
    plt.close(fig)
    episodes=sorted({r['episode_index'] for r in current});windows=sorted({r['sample'] for r in current})
    summary=dict(status='completed_CPU_measured_training_progress',CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'],monitor_source_sha256=sha(__file__),actual_new_branch_updates=len(current),minimum_validation_step=args.minimum_step,
        exact_smoke16_prefix_replay=True,actual_unique_training_episodes=len(episodes),actual_unique_training_windows=len(windows),
        training_episodes=episodes,training_windows=windows,validation_points={mode:[r['step'] for r in records[mode]] for mode in modes},
        figures_directory=str(figures),validation=validation,source_sha256=source_hashes,new_GPU_jobs=0,
        new_control_results=None,scope='Offline fixed episode-level validation only; fixed2000 endpoint unchanged')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# v15实际训练进展','',f'当前已读取{len(current)}次真实更新，覆盖{len(episodes)}个训练episode、{len(windows)}个不同窗口；前16步与独立smoke逐字段精确重放。',
        '',f'验证原始点：{summary["validation_points"]}。四组使用完全相同的20窗口和样本顺序，不补造缺失点，不用这些点改选2000步终点。',
        '',f'图表：{figures}。validation_actual_points.csv保留各原始点，new_branch_training_actual_rows.csv保留新增分支所有真实训练行。',
        '', '读取误差目标是各模型自己的移动clean-student读出；辅助误差降低不能直接解释为统一教师精度或控制鲁棒性提高。训练曲线的100窗口均值仅辅助展示，原始点同时保留。',
        '', '新的闭环成功率仍未在本报告中计算；待固定2000训练终审和完整40开发rollout后，单独汇报配对成功/失败。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['training_episodes','training_windows','validation','source_sha256']},indent=2),flush=True)


if __name__=='__main__':main()
