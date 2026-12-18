"""Verify clean coverage and endpoints, then report the paired held-out measures."""
import csv
import json
import hashlib
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,records):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def main(job):
    out=HERE/('GPU_'+job);proof=read(out/'completed.json')
    assert proof['step']==616 and not proof['smoke'] and proof['protocol']==sha(HERE/'protocol.md') and proof['model']==sha(HERE/'model.py')
    assert proof['rows']==sha(out/'validation.csv') and proof['losses']==sha(out/'train.csv')
    for row in proof['weights']:assert sha(out/row['file'])==row['sha256']
    allrows=table(out/'train.csv');valid=table(out/'validation.csv')
    schedule=read(HERE.parent/'approach_motion_fit/clean_schedule.json')['windows']
    clean={(w['episode'],w['frame']) for w in schedule if w['split']=='train'}
    held={(w['episode'],w['frame']) for w in schedule if w['split']=='validation'}
    assert len(clean)==924 and len(held)==210
    arms=('control','aligned','shuffled');summaries=[];segments=[]
    for epoch in (1,2):
        ordered=[]
        for arm in arms:
            subset=[r for r in allrows if int(r['epoch'])==epoch and r['arm']==arm]
            ids=[(int(r['episode']),int(r['frame'])) for r in subset]
            assert set(ids)==clean and len(ids)==924
            ordered.append(ids)
            for bound in range(0,924,132):
                batch=subset[bound:bound+132]
                segments.append(dict(epoch=epoch,arm=arm,first=bound+1,last=bound+len(batch),
                    action=float(np.mean([float(r['action']) for r in batch])),aux=float(np.mean([float(r['aux']) for r in batch]))))
        assert ordered[0]==ordered[1]==ordered[2]
    save(HERE/'learning_curve.csv',segments)
    for step in (308,616):
        for arm in ('native',*arms):
            rr=[r for r in valid if int(r['step'])==step and r['arm']==arm]
            ks={(int(r['episode']),int(r['frame'])) for r in rr}
            assert ks<=held and len(ks)==len(rr)==(70 if step==308 else 210)
            summaries.append(dict(step=step,arm=arm,windows=len(rr),**{k:np.mean([float(r[k]) for r in rr]) for k in
                ('joint','translation','rotation','grip','true_teacher_kl','permuted_kl','command_change')},changed_grip=sum(int(r['changed_grip']) for r in rr)))
    save(HERE/'validation_summary.csv',summaries)
    by_key={(int(r['step']),r['arm'],int(r['episode']),int(r['frame'])):r for r in valid}
    metrics=('joint','true_teacher_kl','permuted_kl')
    pairs=[]
    for kind,left,right in [('matched_control','aligned','control'),('spatial_control','aligned','shuffled'),('unmodified','aligned','native')]:
        for metric in metrics:
            differences=[]
            for ep,frame in sorted(held):
                a=by_key[616,left,ep,frame];b=by_key[616,right,ep,frame]
                differences.append((int(a['task']),ep,float(a[metric])-float(b[metric])))
            task_means=[np.mean([v for task,e,v in differences if task==t]) for t in range(10)]
            ci=np.quantile(np.random.default_rng(1191).choice(task_means,(20000,10)).mean(1),[.025,.975])
            better=sum(np.mean([v for t,e,v in differences if e==eid])<0 for eid in {r[1] for r in differences})
            pairs.append(dict(comparison=kind,metric=metric,mean_window=np.mean([v for t,e,v in differences]),mean_task=np.mean(task_means),task_low=ci[0],task_high=ci[1],improved_episodes=better))
    save(HERE/'validation_paired.csv',pairs)
    same=[]
    for arm in ('native',*arms):
        first=[r for r in valid if int(r['step'])==308 and r['arm']==arm]
        second=[by_key[616,arm,int(r['episode']),int(r['frame'])] for r in first]
        for step,rs in ((308,first),(616,second)):
            same.append(dict(arm=arm,step=step,n=len(rs),**{k:np.mean([float(r[k]) for r in rs]) for k in metrics}))
    save(HERE/'same_validation_windows.csv',same)
    with (HERE/'learning.md').open('w') as f:
        f.write('# 第四步腕部对齐的 clean 训练与验证\n\n三个分支各遍历全部 924 个固定窗口两次，合计每组 616 次 AdamW 更新。起点和每一次训练样本顺序相同。308 步的验证是 70 个固定窗口；616 步的固定终点是 210 个窗口和 70 条独立示范。下表为终点，越低越好。\n\n| 分支 | 专家联合动作误差 | 真实教师关系 KL | 空间置换 KL | 相对原生改变的夹爪 / 1680 |\n|---|---:|---:|---:|---:|\n')
        for s in summaries[-4:]:f.write('| {arm} | {joint:.5f} | {true_teacher_kl:.5f} | {permuted_kl:.5f} | {changed_grip} |\n'.format(**s))
        f.write(f'\n辅助权重由训练开头 12 个窗口的真实梯度确定，取 {proof["scale"]:.6g}。教师只在训练与离线验证中运行。两个保存点均检查适配器和 AdamW 状态恢复，并在实际原生四步采样中复核输出。[训练曲线原始点](GPU_{job}/train.csv) · [全部验证点](GPU_{job}/validation.csv) · [分组汇总](validation_summary.csv)\n')
    last=proof['weights'][-1]
    (HERE/'training_endpoint.json').write_text(json.dumps(dict(job=job,weights=last['sha256'],path=str(out/last['file']),steps=616,protocol=proof['protocol']),indent=2))
if __name__=='__main__':main(sys.argv[1])
