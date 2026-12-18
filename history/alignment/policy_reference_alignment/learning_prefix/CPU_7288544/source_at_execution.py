"""Predeclared1k learning readback; no model, training or simulator creation."""
from collections import defaultdict
from datetime import datetime,timezone
import csv
import json
import os
from pathlib import Path
import subprocess
import time
from policy_reference_alignment.common import BASE,ROOT,ARMS,read,write,sha,digest

HERE=Path(__file__).resolve().parent
JOBS={'reference_control':'7287300','reference_and_KV':'7287301'}
STEPS=(10000,10016,11000)


def prepare():
    assert not (HERE/'plan.json').exists()
    files=[Path(__file__),HERE/'CPU.sbatch',BASE/'qualification_verified.json',BASE/'CONFIG_LOCK.json',ROOT/'dataset_split_v3.json']
    files += [BASE/'training_plans'/f'{arm}.json' for arm in ARMS]
    p=dict(utc=datetime.now(timezone.utc).isoformat(),jobs=JOBS,steps=list(STEPS),retained_prefix_updates=1000,
      selection='Both predeclared arms, all raw first1000 retained updates, every existing142-window point10000/10016/11000. No checkpoint or case selection.',
      paired_metrics=['action_fm','mae','auxiliary'],bootstrap_draws=10000,bootstrap_seed=20261124,
      bootstrap_unit='episode; mean within episode first. Auxiliary has20 windows/10episodes, action142windows/71episodes.',
      scope='Early clean-data offline learning only. Not a convergence, sampled physical-action effect or OOD control claim.',
      sources={str(f):sha(f) for f in files})
    p['identity_sha256']=digest(p);write(HERE/'plan.json',p)


def terminal_check():
    proc=subprocess.run(['sacct','-X','-n','-P','-j',','.join(JOBS.values()),'-o','JobIDRaw,State,ExitCode'],text=True,capture_output=True,timeout=30)
    if proc.returncode:return dict(transient_error=proc.stderr)
    for line in proc.stdout.splitlines():
        fields=line.split('|')
        if len(fields)>=3 and fields[1].split('+')[0] in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'):
            raise RuntimeError('Original training terminated before fixed1k readback: '+line)
    return dict(raw_sacct=proc.stdout)


def write_csv(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore');w.writeheader();w.writerows(rows)


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=read(HERE/'plan.json');assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==expected for path,expected in p['sources'].items())
    dirs={a:BASE/'training'/a/f'GPU_{j}_attempt_0' for a,j in JOBS.items()}
    deadline=time.monotonic()+35*60
    while not all((d/'validation_11000.json').exists() for d in dirs.values()):
        observed=terminal_check();assert time.monotonic()<deadline, 'Observer deadline, original jobs must remain untouched'
        write(HERE/'status.json',dict(status='waiting_for_both_fixed1k_validation_files',cpu_job=os.environ['SLURM_JOB_ID'],observed=observed))
        time.sleep(30)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir();(out/'inputs').mkdir()
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    q=read(BASE/'qualification_verified.json');training=[];validation=[];values={};coverage={};sources={}
    for arm,directory in dirs.items():
        plan=read(BASE/'training_plans'/f'{arm}.json')
        rows=[]
        for number,path in enumerate([Path(q['results'][arm]['updates_path']),directory/'updates.jsonl']):
            complete=path.read_bytes().rpartition(b'\n')[0]
            part=[json.loads(x) for x in complete.splitlines() if x]
            limit=16 if number==0 else 984;assert len(part)>=limit
            part=part[:limit];rows+=part
            snapshot=out/'inputs'/f'{arm}_{number}_fixed_prefix.jsonl'
            snapshot.write_text(''.join(json.dumps(x)+'\n' for x in part));sources[str(snapshot)]=sha(snapshot)
        assert len(rows)==1000 and [r['step'] for r in rows]==list(range(10001,11001))
        episodes=set();windows=set();stages=defaultdict(int)
        split={e['episode_index']:e for e in read(ROOT/'dataset_split_v3.json')['episodes']}
        for row,spec in zip(rows,plan['schedule'][:1000],strict=True):
            assert row['key']==spec['reference']['key'] and spec['window']['split']=='train'
            ep=spec['window']['episode_index'];frame=spec['window']['frame'];assert split[ep]['split']=='train'
            episodes.add(ep);windows.add(row['key']);stages[min(2,3*frame//split[ep]['length'])]+=1
            training.append(dict(arm=arm,step=row['step'],key=row['key'],episode=ep,frame=frame,
              action_fm=row['action'],video_fm=row['video'],reference_mse=row['reference_loss'],KV_alignment_KL=row['auxiliary']))
        coverage[arm]=dict(retained_updates=1000,distinct_episodes=len(episodes),distinct_windows=len(windows),
                           trajectory_thirds=dict(stages),validation_episodes_used=0)
        for step in STEPS:
            source=directory/f'validation_{step}.json';v=read(source)
            snapshot=out/'inputs'/f'{arm}_validation_{step}.json';snapshot.write_bytes(source.read_bytes());sources[str(source)]=sha(source)
            assert len(v['windows'])==142 and v['episodes']==71 and v['auxiliary_windows']==20
            values[arm,step]=v
            validation.append(dict(arm=arm,step=step,action_fm=v['action_fm'],normalized_continuous_action_MAE=v['action_mae'],
              KV_alignment_KL=v['auxiliary'],action_windows=142,action_episodes=71,auxiliary_windows=20,auxiliary_episodes=10,
              video_validation_loss='unavailable',reference_validation_loss='unavailable',source=str(source),sha256=sha(source)))
    assert values[ARMS[0],10000]==values[ARMS[1],10000]
    contrasts={}
    first={r['index']:r for r in values[ARMS[0],11000]['windows']};second={r['index']:r for r in values[ARMS[1],11000]['windows']}
    assert first.keys()==second.keys()
    for metric in p['paired_metrics']:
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
    write_csv(out/'raw_first1000_training.csv',training);write_csv(out/'validation_points.csv',validation)
    colors=['#4C88B5','#269A8C'];labels=['Reference control','Reference + K/V alignment']
    fig,axes=plt.subplots(2,2,figsize=(11,6))
    fields=['action_fm','video_fm','reference_mse','KV_alignment_KL']
    titles=['Action flow-matching loss','Video flow-matching loss','Fixed-policy reference MSE','K/V alignment KL (training)']
    for ax,field,title in zip(axes.flat,fields,titles):
        for arm,color,label in zip(ARMS,colors,labels):
            selected=[r for r in training if r['arm']==arm and r[field] is not None]
            if not selected:continue
            x=np.array([r['step']-10000 for r in selected]);y=np.array([r[field] for r in selected])
            ax.plot(x,y,lw=.45,alpha=.22,color=color)
            ax.plot(x[99:],np.convolve(y,np.ones(100)/100,mode='valid'),lw=1.4,color=color,label=label)
        ax.set_title(title);ax.set_xlabel('New retained optimizer updates');ax.spines[['top','right']].set_visible(False)
    axes.flat[0].legend(frameon=False);fig.suptitle('Early clean-data learning: raw points and100-point means',fontsize=11)
    fig.tight_layout();fig.savefig(out/'training_losses.png',dpi=170);fig.savefig(out/'training_losses.svg');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,field,title in zip(axes,['action_fm','normalized_continuous_action_MAE','KV_alignment_KL'],
                             ['Action FM,142 windows','Continuous action MAE,142 windows','K/V KL,20 windows']):
        for arm,color,label in zip(ARMS,colors,labels):
            r=[v for v in validation if v['arm']==arm]
            ax.plot([v['step']-10000 for v in r],[v[field] for v in r],'o-',color=color,label=label)
        ax.set_title(title);ax.set_xlabel('New retained updates');ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'validation_losses.png',dpi=170);fig.savefig(out/'validation_losses.svg');plt.close(fig)
    summary=dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256'],coverage=coverage,
      validation=validation,paired1000_contrasts=contrasts,sources=sources,scope=p['scope'],
      new_optimizer_updates=0,GPU_calls=0,new_rollouts=0,Shared_writes=0)
    write(out/'summary.json',summary)
    lines=['# 两组第1000步：真实学习进展','',
      '这是固定5000步计划中的早期离线诊断；不据此改教师、权重、步数或挑选checkpoint。没有新的闭环/OOD结果。',
      '两组均只训练clean LIBERO10，独立从共同v18410k及完整AdamW开始，发布C0曾见过libero_all。',
      '', '| 设置 | 新保留步 | 动作FM | 连续动作MAE | 当前K/V KL |','|---|---:|---:|---:|---:|']
    for row in validation:lines.append(f"| {row['arm']} | {row['step']-10000} | {row['action_fm']:.9g} | {row['normalized_continuous_action_MAE']:.9g} | {row['KV_alignment_KL']:.9g} |")
    lines += ['', '动作指标来自142窗口/71个独立validation episodes，K/V来自其中预锁20窗口/10episodes。MAE只衡量归一化后的前6个连续动作维度；不是物理距离、gripper误差或成功率。',
      '',f'实际训练覆盖：`{json.dumps(coverage,ensure_ascii=False)}`。噪声重复不是独立示范。',
      '',f'第1000步 aligned-control 配对差及描述性episode bootstrap：`{json.dumps(contrasts,ensure_ascii=False)}`。不是多seed显著性检验。',
      '', '图中保留所有实际点，100点均值只辅助展示。训练KV在无监督对照中未计算，保持unavailable；验证video/reference损失没有实际测量，保持unavailable。',
      '', '这三个早期验证点不能证明收敛或平台期，loss下降不能证明OOD控制收益。接下来仍按锁定计划训练到global15000并运行固定开发评测。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(HERE/'LATEST.json',dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],summary=str(out/'summary.json'),sha256=sha(out/'summary.json'),report=str(out/'findings.md')))
    write(HERE/'status.json',dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],new_GPU_calls=0,new_rollouts=0))
    print('FIXED_FIRST1000_LEARNING_READBACK_COMPLETE',out,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'));args=parser.parse_args()
    {'prepare':prepare,'run':main}[args.stage]()
