"""Describe the fixed full-episode comparison without choosing heads on Plus results."""
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    out=HERE/'results'
    proof=json.loads((out/'completed.json').read_text())
    source=read(out/'summary.csv')
    windows=read(out/'validation_windows.csv')
    aligned=[r for r in windows if r['arm']=='future_change']
    pairs=[]
    for ref in ('native','action_only','shuffled_change'):
        other={(r['episode'],r['frame']):r for r in windows if r['arm']==ref}
        episodes={}
        tasks={}
        for r in aligned:
            key=(r['episode'],r['frame']);baseline=other[key]
            episodes.setdefault(int(key[0]),[]).append(float(r['joint'])-float(baseline['joint']))
            tasks[int(key[0])]=int(r['task'])
        by_episode={k:np.mean(d) for k,d in episodes.items()}
        task_means=np.array([np.mean([v for k,v in by_episode.items() if tasks[k]==t]) for t in range(10)])
        lo,hi=np.quantile(np.random.default_rng(78).choice(task_means,(20000,10)).mean(1),[.025,.975])
        pairs.append(dict(reference=ref,mean_episode=np.mean(list(by_episode.values())),better=sum(v<0 for v in by_episode.values()),
                          mean_task=task_means.mean(),task_low=lo,task_high=hi))
    with (out/'paired_episodes.csv').open('w') as f:
        w=csv.DictWriter(f,pairs[0]);w.writeheader();w.writerows(pairs)
    names=dict(native='v184 原生',action_only='只学动作',future_change='正确未来变化',shuffled_change='错配未来变化')
    lines=['# 未来视觉变化在整段任务中能否帮助动作修正？','',
    '沿用原生 v184 的 784-token 输入、四步去噪和八步规划。新头额外读当前双视角视频记忆的压缩表示、当前本体、任务和原生动作。十二维共享状态输出对原动作的修正。冻结的 DINOv2 从示范中提取当前和 16 帧后的外部相机特征。两者的差值监督学生的共享状态。错配对照在同任务、同示范进度三分位中使用另一训练示范的变化。每种方法都经过完整训练、权重序列化和动作精确重算。','',
    '原始 clean LIBERO-10 中的 308 条训练示范提供 5,171 个均匀窗口；71 条按 episode 隔离的验证示范提供 1,179 个窗口。每条示范等权。输入与目标来自数据集解码图像、原始状态和动作。训练与验证开始帧的原生采样共 379 次与现有 v184 接口逐元素相等。','',
    '| 独立 clean 验证 | 联合动作误差 ↓ | 平移 ↓ | 旋转 ↓ | 夹爪错误 / 9432 | 未来变化读出 MSE ↓ |','|---|---:|---:|---:|---:|---:|']
    for r in (r for r in source if r['split']=='validation'):
        label=names[r['arm']]
        if r['arm']=='native':label+='（教师列为训练均值参照）'
        lines.append(f"| {label} | {float(r['joint']):.5f} | {float(r['translation']):.5f} | {float(r['rotation']):.5f} | {r['wrong_grip']} | {float(r['teacher_probe_mse']):.6f} |")
    lines+=['','教师读出用相同的线性探针对各分支冻结的十二维特征拟合，仅用 clean 训练标签，随后评估真实未来变化。夹爪分母为所有窗口内八步的命令数，互相关联。','',
    '| 按示范划分的任务时段 | 原生误差 | 只学动作 | 正确未来变化 | 错配未来变化 |','|---|---:|---:|---:|---:|']
    for i in range(3):
        rows={r['arm']:r for r in source if r['split']==f'validation_third_{i+1}'}
        lines.append(f'| 第 {i+1} 个三分之一 | '+' | '.join(f"{float(rows[n]['joint']):.5f}" for n in names)+' |')
    lines+=['','进度三分位仅用于分析和训练错配分组。运行策略只读当前观测。','',
    ('正确未来变化达到预定的直接评测条件；直接评测另行记录。' if proof['eligible'] else '正确未来变化未同时优于原生、只学动作、错配三组。依据事先固定的规则，本模型未进入直接开发评测，OOD 成功率留空。'),
    '','[全部训练与验证指标](summary.csv) · [逐示范配对](paired_episodes.csv) · [逐窗口](validation_windows.csv) · [训练协议](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
