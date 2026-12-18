"""Render the verified temporal intervention analysis."""
import csv
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def main():
    out=HERE/'results';receipt=json.loads((out/'completed.json').read_text())
    assert receipt['complete']
    rr=read(out/'cases.csv')
    names=['native','during','after','continuous']
    labels=['原版背景','仅抓取窗口','仅窗口结束后','触发后持续']
    conditions=[]
    for a,l in zip(names,labels):
        wins=sum(int(r[a])>int(r['native']) for r in rr)
        losses=sum(int(r[a])<int(r['native']) for r in rr)
        conditions.append((l,receipt['counts'][a],wins,losses))
    lines=['# 背景视觉在任务的哪个时段影响控制？','',
    '覆盖 10 个 LIBERO-10 任务，每个任务两个已暴露背景和两个开局，共 40 例。用同一 v184 策略执行。在指定时段把两路相机画面换成同步 clean 双胞胎的当前图像。每一步核对两套物理状态、成功谓词和终止条件。真实部署没有这两路 clean 画面。','',
    '| 看到同状态 clean 图像的时段 | 成功 / 40 | 相对原版救回 | 相对原版丢失 |','|---|---:|---:|---:|']
    for l,count,wins,losses in conditions:lines.append(f'| {l} | {count}/40 | {wins} | {losses} |')
    intervals=read(out/'effects.csv')
    lines+=['',f"在线门控由 clean 示范拟合，在 {sum(bool(r['trigger']) for r in rr)}/40 条原生背景轨迹触发。触发前所有已执行命令与旧记录一致。两种在窗口内使用 clean 画面的条件，在该窗口结束前的轨迹也逐步一致。总计 {sum(int(r[a+'_steps']) for r in rr for a in names[1:]):,} 个模拟器步核对了物理孪生状态。",'',
    '两个时段在闭环中会相互影响。表中早段和晚段效应各取另一时段开、关时的两种边际差的平均，两项相加等于持续切换相对原版的成功率差。区间按十项任务重抽样。','',
    '| 配对效应 | 成功率差（百分点） | 描述性 95% 区间 |','|---|---:|---:|']
    for x,l in zip(intervals,['窗口内平均贡献','窗口后平均贡献','交互']):
        lines.append(f"| {l} | {float(x['pp']):+.1f} | [{float(x['low']):+.1f}, {float(x['high']):+.1f}] |")
    lines+=['','原版 40 条完整轨迹经哈希复用，此次新增 120 条特权干预轨迹。这些数值只描述一个 checkpoint 在已暴露开发子集上的时序干预。不能用它们替代真实策略的直接 OOD 成绩。','',
    '[逐案例与共同前缀](cases.csv) · [每对设置的成败互换](paired.csv) · [贡献与区间](effects.csv) · [事先固定的协议](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    fig,ax=plt.subplots(figsize=(6.3,2.8),layout='constrained')
    y=np.arange(4)
    ax.barh(y,[r[1] for r in conditions],color=['#6c7883','#be8564','#387776','#305573'])
    for i,r in enumerate(conditions):ax.text(r[1]+.5,i,f'{r[1]}/40',va='center')
    ax.set_yticks(y,['Original background','24-step window only','After the window only','From trigger onward'])
    ax.invert_yaxis();ax.set_xlim(0,44);ax.set_xlabel('Successful tasks on 40 paired background starts')
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'timing.png',dpi=180)
    fig.savefig(out/'timing.pdf')
if __name__=='__main__':main()
