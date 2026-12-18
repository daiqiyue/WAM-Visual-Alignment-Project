"""Compare scheduled clean validation between the 10k and 15k updates, before rollout selection."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
WEEK=HERE.parent
sys.path.insert(0,str(WEEK))
from collect_progress import ARMS,LABELS,sha,teacher_direction

STUDY=WEEK.parent/'teacher_mean_alignment'
OFFSETS=(0,16,1000,2000,5000,10000,15000)
def read(p):
    return json.loads(Path(p).read_bytes())
def table(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    rows=[]; paired=[]; reports={}; valid={}; keys=None
    for arm in ARMS:
        plan=STUDY/'training_plans'/f'{arm}.json'
        cfg=read(plan); refs={str(plan):sha(plan)}
        assert cfg['validation_offsets']==[1000,2000,5000,10000,15000,20000]
        for offset in OFFSETS:
            [src]=(STUDY/'training'/arm).glob(f'GPU_*/validation_{10000+offset}.json')
            assert sha(src.with_name('plan_at_execution.json'))==refs[str(plan)]
            v=read(src);refs[str(src)]=sha(src)
            ids=[(r['episode'],r['index'],r['key']) for r in v['windows']]
            assert len(set(ids))==len(ids)==142 and v['episodes']==71 and set(Counter(k[0] for k in ids).values())=={2}
            if keys is None:keys=ids
            assert keys==ids
            assert v['action_fm']==mean(r['action_fm'] for r in v['windows']) and v['action_mae']==mean(r['mae'] for r in v['windows'])
            assert v['video_validation_loss'] is None and v['reference_validation_loss'] is None
            if offset==15000:
                trace=src.with_name('updates.jsonl')
                with trace.open() as f:
                    boundary=next((r for r in map(json.loads,f) if r['step']==25000),None)
                assert boundary is not None and boundary['key']==cfg['schedule'][14999]['reference']['key']
            valid[arm,offset]=v['windows']
            rows.append(dict(arm=arm,new_updates=offset,action_FM=v['action_fm'],action_MAE=v['action_mae'],
                teacher_MSE_external=v['teacher_mean_MSE'][0],teacher_MSE_wrist=v['teacher_mean_MSE'][1],
                task_MSE_external=v['task_mean_MSE'][0],task_MSE_wrist=v['task_mean_MSE'][1]))
        reports[arm]={'sources':refs,'boundary_update_key':boundary['key']}
        groups=defaultdict(list)
        for old,new in zip(valid[arm,10000],valid[arm,15000],strict=True):
            groups[new['episode']].append((new['mae']-old['mae'],new['action_fm']-old['action_fm'],
                new['teacher_mean_MSE'][0]-old['teacher_mean_MSE'][0],new['teacher_mean_MSE'][1]-old['teacher_mean_MSE'][1]))
        for episode,data in groups.items():
            v=np.mean(data,axis=0)
            paired.append(dict(arm=arm,episode=episode,MAE_change=v[0],FM_change=v[1],external_teacher_MSE_change=v[2],wrist_teacher_MSE_change=v[3]))
    episodes,contrasts=teacher_direction(reports,(10000,15000))
    out=HERE/'through_15000';out.mkdir()
    table(out/'points.csv',rows);table(out/'episode_changes.csv',paired);table(out/'direction.csv',contrasts)
    fig,axes=plt.subplots(2,2,figsize=(9,6.2),layout='constrained')
    for ax,(key,label) in zip(axes.flat,[('action_MAE','Normalized action MAE'),('action_FM','Action flow-matching loss'),
                                      ('teacher_MSE_external','External camera · teacher MSE'),('teacher_MSE_wrist','Wrist camera · teacher MSE')]):
        for arm,name in zip(ARMS,LABELS,strict=True):
            rs=[r for r in rows if r['arm']==arm]
            ax.plot([r['new_updates'] for r in rs],[r[key] for r in rs],marker='o',ms=3,label=name)
        ax.set(xlabel='New optimizer updates',ylabel=label);ax.grid(alpha=.18)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle('Clean LIBERO-10 validation · 142 fixed windows, 71 episodes')
    fig.savefig(out/'progress.png',dpi=180);plt.close(fig)
    zh={'mean_none':'无新增均值对齐','mean_task':'任务均值对照','mean_teacher':'V-JEPA2 图像教师'}
    lines=['# 三组新增 15,000 步时的 clean 验证','','预定时间点共用 71 条独立验证示范，每条两个固定窗口。下表 MSE 均针对同一图像教师目标测量。动作 MAE 汇总每个窗口有效的六维连续控制命令。','','| 策略 | 动作 MAE | 动作 FM | 外部教师 MSE | 腕部教师 MSE | 相对本组 10k，动作 MAE 下降的示范 |','|---|---:|---:|---:|---:|---:|']
    for r in (r for r in rows if r['new_updates']==15000):
        n=sum(e['MAE_change']<0 for e in paired if e['arm']==r['arm'])
        lines.append(f"| {zh[r['arm']]} | {r['action_MAE']:.8f} | {r['action_FM']:.8f} | {r['teacher_MSE_external']:.6f} | {r['teacher_MSE_wrist']:.6f} | {n}/71 |")
    lines+=['','15k 只有验证记录；闭环比较使用各组 20k 终点。视频和参考策略的验证损失未测量。','',
        '[原始点](points.csv) · [验证曲线](progress.png) · [逐示范变化](episode_changes.csv) · [表示方向对照](direction.csv)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    (out/'sources.json').write_text(json.dumps(reports,indent=2))
    print('\n'.join(lines[4:10]),flush=True)

if __name__=='__main__':main()
