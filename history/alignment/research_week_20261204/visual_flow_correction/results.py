"""Audit actual held-out predictions and the fixed promotion condition."""
import csv
import sys
from pathlib import Path
import json
import numpy as np
from .fit import sha,read,HERE

def main(jobs):
    data=[]
    for s,j in enumerate(jobs):
        p=HERE/('GPU_'+j);r=read(p/'completed.json');f=p/'windows.csv'
        assert r['stage']=='validate' and r['shard']==s and sha(f)==r['file'] and r['protocol']==sha(HERE/'protocol.md')
        with f.open() as h:data+=list(csv.DictReader(h))
    assert len(data)==len(set((r['episode'],r['frame'],r['arm']) for r in data))==840
    arms=('native','body','dino','shuffled');keys=['joint','translation','rotation','gripper','cont_gripper','command_change']
    out=HERE/'validation';out.mkdir();summary=[];matrix={};tasks=None
    for a in arms:
        rs=sorted((r for r in data if r['arm']==a),key=lambda r:(int(r['episode']),int(r['frame'])))
        ids=np.array([int(r['episode']) for r in rs]);assert len(set(ids))==70 and all((ids==i).sum()==3 for i in set(ids))
        part=np.array([int(r['task']) for r in rs])
        if tasks is not None:np.testing.assert_array_equal(part,tasks)
        tasks=part;matrix[a]=np.array([float(r['joint']) for r in rs])
        summary.append(dict(arm=a,**{k:np.mean([float(r[k]) for r in rs]) for k in keys},gripper_flips=sum(int(r['grip_flips']) for r in rs)))
    def save(file,rows):
        with (out/file).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save('windows.csv',data);save('summary.csv',summary)
    native_grip={(r['episode'],r['frame']):int(round(8*float(r['gripper']))) for r in data if r['arm']=='native'}
    flip_rows=[]
    for arm in arms:
        for block in range(3):
            subset=[r for r in data if r['arm']==arm and int(r['block'])==block]
            flips=sum(int(r['grip_flips']) for r in subset)
            delta=sum(native_grip[r['episode'],r['frame']]-int(round(8*float(r['gripper']))) for r in subset)
            assert abs(delta)<=flips and (flips+delta)%2==0
            flip_rows.append(dict(arm=arm,block=block,windows=len(subset),steps=8*len(subset),
                joint=np.mean([float(r['joint']) for r in subset]),repaired_grip=(flips+delta)//2,
                newly_wrong_grip=(flips-delta)//2))
    save('phase_and_gripper.csv',flip_rows)
    pairs=[]
    for ref in ('native','body','shuffled'):
        diff=matrix['dino']-matrix[ref]
        cluster=np.array([diff[tasks==t].mean() for t in range(10)])
        ci=np.quantile(np.random.default_rng(42).choice(cluster,(20000,10)).mean(axis=1),[.025,.975])
        pairs.append(dict(reference=ref,mean_window=diff.mean(),mean_task=cluster.mean(),task_low=ci[0],task_high=ci[1],episodes_improved=sum(diff[ids==i].mean()<0 for i in set(ids))))
    save('paired.csv',pairs)
    promote=all(matrix['dino'].mean()<matrix[a].mean() for a in ('native','body','shuffled'))
    (out/'completed.json').write_text(json.dumps(dict(promoted=bool(promote),windows=210,episodes=70,policy_rollouts=0,results=sha(out/'windows.csv'),weights=read(HERE/'fit/completed.json')['weights'],jobs=jobs),indent=2))
    text=['# clean 留出示范上的第三步动作修正','','在 70 条独立 clean 示范各三个窗口执行完整四步采样。每个端点与专家同一窗口的八步控制比较。闭环成功率另行计量。','',
    '| 分支 | 联合误差 | 平移 | 旋转 | 夹爪开闭 | 连续夹爪误差 | 改变的夹爪时点 / 1680 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:text.append('| {arm} | {joint:.5f} | {translation:.5f} | {rotation:.5f} | {gripper:.5f} | {cont_gripper:.5f} | {gripper_flips} |'.format(**r))
    text+=['','达到预设直接评测门槛。' if promote else '没有达到直接评测门槛。正确视觉必须同时优于原生、仅本体及错配视觉。','',
           '[逐窗真实动作误差](windows.csv) · [配对比较与不确定性](paired.csv) · [训练和验证的辅助预测误差](../fit/residual_fit.csv) · [固定规则](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(text)+'\n');print('\n'.join(text))
if __name__=='__main__':main(sys.argv[1:])
