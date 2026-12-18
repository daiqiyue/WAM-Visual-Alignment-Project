"""CPU-only snapshot of actual baseline continuation logs and validation points."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text()) if path.exists() else None

def main():
    old=BASE/'outputs/full_data500_attempt0/multilayer_baseline/seed0'
    current=BASE/'outputs/adequacy5000_attempt0/multilayer_baseline/seed0'
    train=[]
    for folder in [old,current]:
        # The writer appends complete lines; ignore an in-flight final fragment.
        contents=(folder/'updates.jsonl').read_bytes()
        for line in contents.splitlines(keepends=True):
            if not line.endswith(b'\n'):continue
            train.append(dict(json.loads(line),source=str(folder/'updates.jsonl')))
    steps=[row['step'] for row in train]
    assert steps==list(range(1,max(steps)+1)), 'Training records must be contiguous and unique'
    validation=[]
    for folder in [old,current]:
        for path in folder.glob('validation_*.json'):
            step=int(path.stem.rsplit('_',1)[1])
            if step>max(steps):continue
            metric=read(path)
            validation.append(dict(step=step,action_loss=metric['mean_action_loss'],
                                   windows=metric['windows'],episodes=metric['episodes'],source=str(path)))
    validation.sort(key=lambda row:row['step'])
    figures=BASE/'figures'
    for filename,rows in [('adequacy_training_points.csv',[{k:r[k] for k in ['step','action_loss','video_loss','source']} for r in train]),
                          ('adequacy_validation_points.csv',validation)]:
        with (figures/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ax,key,title in zip(axes,['action_loss','video_loss'],['Action flow-matching loss','Video flow-matching loss']):
        selected=[r for r in train if r[key] is not None]
        x=np.array([r['step'] for r in selected]);y=np.array([r[key] for r in selected])
        ax.plot(x,y,color='#2475ad',alpha=.18,lw=.6,label='Train: raw updates')
        window=100
        if len(y)>=window:
            ax.plot(x[window-1:],np.convolve(y,np.ones(window)/window,mode='valid'),color='#2475ad',lw=1.8,label='Train: trailing 100 updates')
        if key=='action_loss':
            ax.plot([r['step'] for r in validation],[r['action_loss'] for r in validation],
                    'o-',color='#d66027',lw=1.5,label='Fixed validation: 20 windows')
        ax.axvline(500,color='gray',ls=':',lw=.9)
        ax.set(xlabel='Optimizer updates',ylabel='Loss',title=title)
        ax.grid(axis='y',alpha=.16);ax.legend(frameon=False,fontsize=8)
    fig.suptitle(f'Fresh-head baseline: measured through update {max(steps):,}',fontsize=12)
    for suffix in ['png','pdf']:fig.savefig(figures/f'adequacy_training_loss.{suffix}',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.7,3.5),layout='constrained')
    ax.plot([r['step'] for r in validation],[r['action_loss'] for r in validation],'o-',color='#2475ad')
    for row in validation:
        ax.annotate(f"{row['action_loss']:.3f}",(row['step'],row['action_loss']),xytext=(4,7),textcoords='offset points',fontsize=9)
    ax.set(xlabel='Optimizer updates',ylabel='Validation action FM loss',title='Baseline adequacy check: measured points only')
    ax.grid(axis='y',alpha=.18)
    for suffix in ['png','pdf']:fig.savefig(figures/f'adequacy_validation_loss.{suffix}',dpi=180)
    plt.close(fig)
    status=read(current/'status.json')
    clean=read(BASE/'outputs/adequacy5000_control_attempt0/multilayer_baseline/seed0/status.json')
    snapshot=dict(updated_UTC=datetime.now(timezone.utc).isoformat(),training_status=status,
                  measured_updates=max(steps),validation=validation,
                  last100_training_means={key:float(np.mean([r[key] for r in train[-100:] if r[key] is not None])) for key in ['action_loss','video_loss']},
                  clean_rollout_status='not run' if clean is None else clean['status'],
                  clean_successes=None if clean is None or clean['status']!='completed' else sum(bool(r['success']) for r in clean['results']),
                  fixed_clean_cases=4,
                  teacher_and_SVAM_training_decision='hold pending completed baseline5000 clean-control evidence; no new branch submitted',
                  limitations=['fixed20 diagnostic validation windows','no claim of convergence from sparse fluctuating points',
                               'raw training loss and fixed validation use different samples/noise','S-VAM additionally requires a matched frozen-video baseline'])
    (BASE/'evidence/adequacy_loss_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    report=['# 训练充分性检查：当前快照','',f"UTC: {snapshot['updated_UTC']}",'',
            f"基线状态：{status['status']}；日志已测量{max(steps)}/5000次优化器更新。",
            f"5000步clean评测：{snapshot['clean_rollout_status']}；成功数：{snapshot['clean_successes']}，计划4条。未运行不记作0/4。",'',
            '| 更新数 | 验证动作FM loss |','|---:|---:|']
    report += [f"| {r['step']} | {r['action_loss']:.6f} |" for r in validation]
    report += ['', '图中圆点均为实际验证，无插值测量；训练原始点全部保留，100步滑动均值仅辅助阅读。',
               '验证为固定20个episode-disjoint窗口，不是完整验证集或控制成功率。',
               '当前验证有波动，不能据此宣布平台、收敛或alignment收益。',
               '决策：先完成原定5000步和固定clean检查，暂缓Theia及S-VAM训练。',
               '若基线仍无有效控制，先诊断动作学习与采样；不靠新增教师实验解决基线控制地板。',
               '若基线产生有效控制，再规划等预算Theia/DINOv2/无对齐对照；S-VAM还需匹配冻结视频基线。',
               '本次没有提交新分支或新评测作业。','']
    (BASE/'adequacy_latest.md').write_text('\n'.join(report))
    print(json.dumps({k:v for k,v in snapshot.items() if k!='training_status'},indent=2))

if __name__=='__main__':main()
