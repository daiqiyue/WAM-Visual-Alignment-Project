"""Publish complete fixed5k learning curves as soon as both CPU audits pass."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
from policy_reference_alignment.common import BASE,ROOT,ARMS,read,write,sha,digest,done

HERE=Path(__file__).resolve().parent
STEPS=(10000,10016,11000,12500,15000)
GPU_JOBS=('7287194','7287300','7287301')


def prepare():
    assert not (HERE/'plan.json').exists()
    files=[Path(__file__),HERE/'CPU.sbatch',BASE/'CONFIG_LOCK.json',BASE/'qualification_verified.json',
        BASE/'training_plans/reference_control.json',BASE/'training_plans/reference_and_KV.json',ROOT/'dataset_split_v3.json']
    p=dict(utc=datetime.now(timezone.utc).isoformat(),steps=list(STEPS),updates_per_arm=5000,
        bootstrap_seed=20261124,bootstrap_draws=10000,bootstrap_unit='independent validation episode',
        fixed_training_GPU_job_ids=list(GPU_JOBS),fixed_final_audit_jobs=['7287407','7287408'],
        metrics=['action_fm','mae','auxiliary'],new_OOD_results_available=False,
        selection='All predeclared endpoints and all10000 retained raw records. Fixed15000 evaluated regardless of curves; no checkpoint selection.',
        sources={str(f.relative_to(ROOT)):sha(f) for f in files})
    p['identity_sha256']=digest(p);write(HERE/'plan.json',p)


def table(path,rows):
    with path.open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=read(HERE/'plan.json');assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/name)==expected for name,expected in p['sources'].items())
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir();(out/'inputs').mkdir()
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    training=[];validation=[];coverage={};values={};proofs={};seconds={}
    q=read(BASE/'qualification_verified.json')
    split={e['episode_index']:e for e in read(ROOT/'dataset_split_v3.json')['episodes']}
    for arm in ARMS:
        source=BASE/f'{arm}_training_verified.json';audit=read(source);done(audit['audit_job'])
        assert audit['completed'] and audit['full5000_schedule_exact'] and audit['three_complete_FP32_states_verified']
        r=audit['result'];done(r['job']);assert r['step']==15000 and r['newly_retained_updates_including_qualification']==5000
        checkpoint=r['checkpoint'];assert sha(checkpoint['path'])==checkpoint['sha256']
        proofs[str(source)]=sha(source);rows=[]
        for ordinal,path in enumerate([q['results'][arm]['updates_path'],r['updates_path']]):
            path=Path(path);raw=path.read_bytes();part=[json.loads(line) for line in raw.splitlines() if line]
            assert len(part)==(16 if ordinal==0 else 4984)
            (out/'inputs'/f'{arm}_{ordinal}_updates.jsonl').write_bytes(raw);proofs[str(path)]=sha(path);rows.extend(part)
        assert [row['step'] for row in rows]==list(range(10001,15001))
        plan=read(BASE/'training_plans'/f'{arm}.json');episodes=set();windows=set();stages=defaultdict(int);tasks=defaultdict(int)
        for row,spec in zip(rows,plan['schedule'],strict=True):
            assert row['key']==spec['reference']['key'] and spec['window']['split']=='train'
            e=spec['window']['episode_index'];frame=spec['window']['frame'];assert split[e]['split']=='train'
            episodes.add(e);windows.add(row['key']);stages[min(2,3*frame//split[e]['length'])]+=1;tasks[split[e]['task_index']]+=1
            training.append(dict(arm=arm,new_updates=row['step']-10000,key=row['key'],episode=e,frame=frame,
                action_fm=row['action'],video_fm=row['video'],reference_MSE=row['reference_loss'],KV_KL=row['auxiliary'],gradient_norm=row['gradient_norm']))
        coverage[arm]=dict(retained_updates=5000,distinct_episodes=len(episodes),distinct_RGB_windows=len(windows),
            trajectory_thirds=dict(stages),task_updates=dict(tasks),validation_episodes_used=0,
            actual_video_FM_updates=sum(row['video'] is not None for row in rows),
            actual_KV_supervised_updates=sum(row['auxiliary'] is not None for row in rows))
        assert len(episodes)==308 and len(windows)==4880 and all(n==500 for n in tasks.values())
        files=sorted((BASE/'training'/arm).glob('GPU_*/validation_*.json'))
        assert sorted(int(f.stem.split('_')[-1]) for f in files)==list(STEPS)
        for path in files:
            step=int(path.stem.split('_')[-1]);v=read(path)
            assert len(v['windows'])==142 and v['episodes']==71 and v['auxiliary_windows']==20
            values[arm,step]=v;proofs[str(path)]=sha(path)
            (out/'inputs'/f'{arm}_validation_{step}.json').write_bytes(path.read_bytes())
            validation.append(dict(arm=arm,new_updates=step-10000,action_fm=v['action_fm'],continuous_normalized_MAE=v['action_mae'],
                KV_KL=v['auxiliary'],video_validation_loss='unavailable',reference_validation_loss='unavailable',source=str(path),source_sha256=sha(path)))
    assert values[ARMS[0],10000]==values[ARMS[1],10000]
    contrasts={}
    first={r['index']:r for r in values[ARMS[0],15000]['windows']};second={r['index']:r for r in values[ARMS[1],15000]['windows']}
    assert first.keys()==second.keys()
    for metric in p['metrics']:
        grouped=defaultdict(list)
        for i,a in first.items():
            b=second[i];assert (a['key'],a['episode'])==(b['key'],b['episode'])
            if a[metric] is None or b[metric] is None:
                assert a[metric] is None and b[metric] is None;continue
            grouped[a['episode']].append(b[metric]-a[metric])
        ep=np.array([np.mean(x) for x in grouped.values()]);gen=np.random.default_rng(p['bootstrap_seed'])
        draws=ep[gen.integers(0,len(ep),(p['bootstrap_draws'],len(ep)))].mean(1)
        contrasts[metric]=dict(aligned_minus_control=float(ep.mean()),episodes=len(ep),windows=sum(map(len,grouped.values())),
            descriptive_episode_bootstrap_95=list(map(float,np.quantile(draws,[.025,.975]))))
    raw=subprocess.check_output(['sacct','-D','-X','-n','-P','-j',','.join(GPU_JOBS),
        '-o','JobIDRaw,State,ElapsedRaw,AllocTRES%300,Start,End'],text=True)
    (out/'training_qualification_sacct_all_allocations.txt').write_text(raw)
    allocations=[]
    for line in raw.splitlines():
        f=line.split('|')
        if len(f)<6:continue
        assert f[0] in GPU_JOBS and f[1].split('+')[0] in ('COMPLETED','REQUEUED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL')
        tres=dict(x.rsplit('=',1) for x in f[3].split(',') if '=' in x)
        assert int(tres.get('gres/gpu','0'))==1
        allocations.append(dict(job=f[0],state=f[1],elapsed_seconds=int(f[2]),GPUs=1,start=f[4],end=f[5],allocated_TRES=f[3]))
    assert {a['job'] for a in allocations}==set(GPU_JOBS) and len(allocations)==5
    gpu_seconds=sum(a['elapsed_seconds'] for a in allocations)
    table(out/'raw_first5000_training.csv',training);table(out/'validation_points.csv',validation);table(out/'all_training_GPU_allocations.csv',allocations)
    colors=['#4C88B5','#269A8C'];labels=['Reference control','Reference + V-JEPA2 K/V']
    fig,axes=plt.subplots(2,2,figsize=(11,6))
    for ax,field,title in zip(axes.flat,['action_fm','video_fm','reference_MSE','KV_KL'],['Action FM loss','Video FM loss','Fixed-policy reference MSE','K/V alignment KL']):
        for arm,color,label in zip(ARMS,colors,labels):
            selected=[r for r in training if r['arm']==arm and r[field] is not None]
            if not selected:continue
            x=np.array([r['new_updates'] for r in selected]);y=np.array([r[field] for r in selected])
            ax.plot(x,y,color=color,alpha=.17,lw=.4)
            ax.plot(x[99:],np.convolve(y,np.ones(100)/100,mode='valid'),color=color,label=label,lw=1.3)
        ax.set_title(title);ax.set_xlabel('New optimizer updates');ax.spines[['top','right']].set_visible(False)
    axes.flat[0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'training_losses.png',dpi=180);fig.savefig(out/'training_losses.svg');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,field,title in zip(axes,['action_fm','continuous_normalized_MAE','KV_KL'],['Validation action FM','Validation continuous action MAE','Validation K/V alignment KL']):
        for arm,color,label in zip(ARMS,colors,labels):
            selected=sorted([r for r in validation if r['arm']==arm],key=lambda r:r['new_updates'])
            ax.plot([r['new_updates'] for r in selected],[r[field] for r in selected],'o-',label=label,color=color)
        ax.set_title(title,fontsize=10);ax.set_xlabel('New optimizer updates');ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'validation_losses.png',dpi=180);fig.savefig(out/'validation_losses.svg');plt.close(fig)
    summary=dict(status='completed_fixed5000_training_learning_report',CPU_job=os.environ['SLURM_JOB_ID'],
        plan=p['identity_sha256'],coverage=coverage,validation=validation,paired_final_contrasts=contrasts,
        qualification_and_main_allocated_GPU_seconds=gpu_seconds,qualification_and_main_allocated_GPU_hours=gpu_seconds/3600,
        allocations=allocations,proofs=proofs,new_training_updates=0,new_rollouts=0,GPU_calls=0,Shared_writes=0,
        cost_scope='Only actual new qualification7287194 and two actual paired main jobs, all requeue allocations. Includes setup/validation/save/probes; excludes reused old controls, prior C0 primitive, evaluation and separate legacy codec qualification.')
    write(out/'summary.json',summary)
    lines=['# 完整5000步：训练、验证和真实GPU费用','',
        '两组均经最终CPU审核，独立从共同v18410k及完整AdamW开始，固定新增5000更新；不是新action head从头训练。共同初始化已有clean腕部定位监督，发布基座见过libero_all。',
        '图保留全部10000条原始更新及全部10个实际验证点，100点均值仅辅助展示。训练仅clean LIBERO10，固定15000终点不按曲线选择。',
        '', '| 设置 | 新更新 | 动作FM | 连续动作MAE | 当前K/V KL |','|---|---:|---:|---:|---:|']
    for row in sorted(validation,key=lambda r:(r['arm'],r['new_updates'])):
        lines.append(f"| {row['arm']} | {row['new_updates']} | {row['action_fm']:.9g} | {row['continuous_normalized_MAE']:.9g} | {row['KV_KL']:.9g} |")
    lines += ['', '动作验证142窗口/71独立episodes，K/V其中20窗口/10episodes；MAE只计归一化连续六维，不是gripper误差或成功率。验证video/reference损失没有测量，保持unavailable。',
        '', f'实际覆盖：`{json.dumps(coverage,ensure_ascii=False)}`。4880个RGB窗与此前阶段重复；不同噪声不是新示范或新图像覆盖。',
        '',f'终点配对差及描述性episode区间：`{json.dumps(contrasts,ensure_ascii=False)}`。一个训练seed，不能当多seed显著性检验。',
        '',f'本轮资格+两组主训练全部5个实际GPU allocation合计 **{gpu_seconds}秒 / {gpu_seconds/3600:.6f} GPU小时**。包含加载、验证、保存、丢弃探针，不含排队、复用对照、之前reference primitive、开发评测和独立旧完整头codec验收。',
        '', '辅助验证进展、动作误差和闭环收益分别解释。当前报告不包含新成功率，不因曲线下降自动追加训练；继续已锁20 clean+120旧Plus开发案例/组。',
        '关系loss存在去均值/正尺度/通道基底的不辨识性，独立CPU数值说明在loss_invariance/。该合成性质不是实际OOD失败的因果证明，动作和参考目标也提供间接约束。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(HERE/'LATEST.json',dict(CPU_job=os.environ['SLURM_JOB_ID'],summary=str(out/'summary.json'),report=str(out/'findings.md'),sha256=sha(out/'summary.json')))
    print('COMPLETE_FIXED5000_LEARNING_AND_ALLOCATION_COST_REPORT',gpu_seconds,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'));args=parser.parse_args()
    {'prepare':prepare,'run':main}[args.stage]()
