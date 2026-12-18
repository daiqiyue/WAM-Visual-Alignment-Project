"""Report action-neighbour changes by demonstration, alongside opening robustness."""
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def report(folder):
    verified=read(folder/'completed.json')
    query=[r for r in table(folder/'queries.csv') if r['bank']=='task_only']
    names=('teacher','action_teacher','bounded_teacher','bounded_teacher_shuffled','native','bounded_native')
    lookup={a:{(int(r['episode']),int(r['frame'])):r for r in query if r['method']==a} for a in names}
    diffs=[]
    details=[]
    rng=np.random.default_rng(7549204);draw=rng.integers(0,10,(20000,10))
    for a,b in [('bounded_teacher','teacher'),('bounded_teacher','bounded_teacher_shuffled'),('bounded_native','native'),('bounded_teacher','bounded_native')]:
        left,right=lookup[a],lookup[b]
        assert left.keys()==right.keys() and len(left)==142
        changes=[];by_task={i:[] for i in range(10)};by_ep={}
        for key,l in left.items():
            r=right[key]
            d=float(l['MAE'])-float(r['MAE'])
            by_task[int(l['task'])].append(d)
            by_ep.setdefault(key[0],[]).append(d)
            changes.append((l['neighbor'],l['neighbor_frame'])!=(r['neighbor'],r['neighbor_frame']))
        assert all(len(v)==2 for v in by_ep.values()) and len(by_ep)==71
        means=np.array([np.mean(by_task[i]) for i in range(10)])
        ep_means=np.array([np.mean(v) for v in by_ep.values()])
        low,high=np.quantile(means[draw].mean(1),[.025,.975])
        diffs.append(dict(left=a,right=b,changed_queries=sum(changes),episodes_improved=int((ep_means<0).sum()),
            episodes_tied=int((ep_means==0).sum()),episodes_worse=int((ep_means>0).sum()),pooled=float(ep_means.mean()),task_mean=float(means.mean()),task_low=float(low),task_high=float(high)))
        for t,m in enumerate(means):details.append(dict(left=a,right=b,task=t,windows=len(by_task[t]),delta_MAE=m))
    for name,rows in [('paired.csv',diffs),('by_task.csv',details)]:
        with (folder/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    vals={r['method']:r for r in table(folder/'metrics.csv') if r['bank']=='task_only'}
    old=table(HERE.parent/'clean_action_neighbors/starts_GPU_7548617/cases.csv')
    old_counts={m:sum(int(r['correct']) for r in old if r['method']==m) for m in {r['method'] for r in old}}
    new=verified['starts']
    lines=['# 用 clean 专家动作调整完整视觉距离','',
           '训练只用 308 条 clean 示范。测试时用当前画面寻找同任务中视觉最接近的训练片段，直接比较这个片段之后八步与查询示范的专家动作。主要比较不提供专家所处的任务阶段。另用已保存的 120 个扰动开局检查能否从同任务两个 clean 开局中找到对应物理状态。','',
           '| 检索表示 | 八步动作误差 ↓ | 开局匹配 |','|---|---:|---:|']
    labels={'teacher':'V-JEPA2 完整视觉','action_teacher':'只保留教师预测动作','bounded_teacher':'完整教师 + 有界动作距离','bounded_teacher_shuffled':'完整教师 + 打乱动作标签','native':'原生动作 K/V','bounded_native':'原生 K/V + 有界动作距离'}
    for a in names:
        count=new[a]['total'] if a in new else old_counts[a]
        lines.append(f"| {labels[a]} | {float(vals[a]['MAE']):.5f} | {count}/120 |")
    d=diffs[0]
    lines+=['',f"完整教师加入正确动作监督后，142 个验证窗口中有 {d['changed_queries']} 个选中了不同的训练片段。71 条示范按两窗口取平均，有 {d['episodes_improved']} 条改善、{d['episodes_worse']} 条退化、{d['episodes_tied']} 条相同。按十个任务等权重采样的配对误差差值为 {d['task_mean']:+.5f}，95% 描述区间 [{d['task_low']:+.5f}, {d['task_high']:+.5f}]。两个教师有界版本对 120 个开局的二选一均与未经动作调整的教师逐例相同。",
           '', '距离的变化量来自 clean 回归的谱范数，平方距离介于原距离平方到其两倍之间。该设置通过预登记的离线筛查；原生 K/V 检索的动作误差仍然更低，不能据此主张策略更稳健。训练用真实未来动作作为监督，推理检索均未读取查询未来。','',
           '[逐窗口](queries.csv) · [逐示范方向与按任务重采样](paired.csv) · [逐开局](starts.csv) · [预定方案](../plan.md)']
    (folder/'findings.md').write_text('\n'.join(lines)+'\n')
    print(lines[-5])


if __name__=='__main__':
    report(Path(sys.argv[1]))
