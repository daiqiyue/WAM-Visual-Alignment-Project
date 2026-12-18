"""Read the complete no-update GPU gradient experiment."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


def report(folder):
    receipt=json.loads((folder/'completed.json').read_text())
    source=folder/'gradients.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==receipt['results_sha256']
    assert receipt['exact_action_and_resume_state'] and receipt['policy_updates']==receipt['new_rollouts']==0
    with source.open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==120
    lines=['# 关系对齐是否到达真实策略参数','',
           '从共同 v184 10k 权重恢复完整 Cosmos 视频模型与动作 DiT。在固定的 30 个 clean 训练窗口（10 个任务，每项 3 个阶段）上比较同一动作前向的参数梯度。每个查询仅与其他训练示范的同任务锚点比较。','',
           '| 参数组 | 有界教师非零 / 30 | 有界教师与动作损失的梯度余弦 | 有界教师与原始教师 | 有界教师与打乱锚点 |',
           '|---|---:|---:|---:|---:|']
    names={'video':'视频 LoRA','bridge':'视觉桥接器','value':'动作 V LoRA','query':'动作 Q LoRA'}
    for name,label in names.items():
        group=[r for r in rows if r['group']==name]
        assert len({(r['task'],r['stage']) for r in group})==len(group)==30
        def stat(k):
            x=[float(r[k]) for r in group if r[k]!='']
            return f'{median(x):+.4f}' if x else '无直接梯度'
        n=sum(float(r['bounded_teacher_norm'])>0 for r in group)
        lines.append(f"| {label} | {n}/30 | {stat('bounded_teacher_vs_action')} | {stat('raw_teacher_vs_bounded')} | {stat('shuffled_anchor_vs_bounded')} |")
    lines+=['','各余弦列取 30 个窗口的中位数。有界教师与原始教师都使用正确的 clean 示范身份。打乱对照只在同任务同阶段内错开训练锚点。目标直接约束实际读取的当前 K/V，Q LoRA 缺少直接梯度符合这个前向位置。原生对照在本次实验中取共同初始化的冻结目标。策略参数、优化器与 RNG 的摘要、固定观察上的执行动作在测量前后相同。','',
            '[逐窗完整梯度](gradients.csv) · [训练前验证](completed.json) · [隔离示范的动作误差](../heldout_CPU_7549306/findings.md)']
    (folder/'findings.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[5:10]))


if __name__=='__main__':
    report(Path(sys.argv[1]))
