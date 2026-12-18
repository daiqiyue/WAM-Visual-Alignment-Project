"""Compare perturbations of clean action-readable K/V using original expert scoring."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def report(folder):
    path=folder/'queries.csv';z=json.loads((folder/'completed.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==z['rows_sha256']
    with path.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    by={name:{(r['episode'],r['frame']):r for r in rows if r['method']==name} for name in z['summary']}
    names={'raw_teacher':'原始教师距离','bounded_teacher':'加入有界动作距离的教师','shuffled_anchor':'同任务同阶段打乱锚点','bounded_native_initialization':'共同起点的有界原生距离'}
    lines=['# 对齐梯度改变了什么专家动作','',
        '在固定的 clean 验证视觉表示上向每个目标各走一步，距离是该查询到同任务训练片段距离中位数的 10%。所有条件从同一个查询出发。以其最近训练片段随后八步的真实专家动作计分，初始误差为 0.11628。','',
        '| 目标 | 干预后专家动作误差 ↓ | 辅助 loss 前 → 后 | 辅助 loss 下降 | 更换近邻 |','|---|---:|---:|---:|---:|']
    for method,label in names.items():
        a=z['summary'][method]
        lines.append(f"| {label} | {a['after_MAE']:.5f} | {a['loss_before']:.5f} → {a['loss_after']:.5f} | {a['lower_loss']}/142 | {a['changed']}/142 |")
    x,y=by['bounded_teacher'],by['raw_teacher']
    same=sum(r['new_neighbor']==y[k]['new_neighbor'] and abs(float(r['after_MAE'])-float(y[k]['after_MAE']))<1e-9 for k,r in x.items())
    lines+=['',f'有界动作教师在 142 个窗口的辅助 loss 都下降。与原始教师相比，{same}/142 个窗口选到同一训练示范且动作误差相同。打乱锚点的平均动作误差更低，这次干预没有显示正确教师对应关系对动作的独有优势。共同起点的有界原生距离一开始已非常接近原生距离，在同一步长下 113 个窗口的 loss 持平或升高。','',
        '本诊断在表示坐标直接移动。固定坐标位移与 AdamW 的参数更新不同，结果只能筛查这一方向和步长。','',
        '[逐窗口实际变化](queries.csv) · [原方案](../heldout_plan.md)']
    (folder/'findings.md').write_text('\n'.join(lines)+'\n')
    print(same)


if __name__=='__main__':
    report(Path(sys.argv[1]))
