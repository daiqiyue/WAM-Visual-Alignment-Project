"""Report paired changes in expert-action error at the original preregistered windows."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent/('GPU_'+sys.argv[1])
receipt=json.loads((out/'completed.json').read_text())
for f,h in receipt['sources'].items():
    assert hashlib.sha256((out/f).read_bytes()).hexdigest()==h
with (out/'cases.csv').open() as f:
    rows=list(csv.DictReader(f))
arms={'native':'原生动作','state_action':'仅本体与原生动作','position_prior':'任务位置先验','memory':'原生视觉定位',
      'dino':'DINOv2 定位','dino_shuffled':'错配 DINOv2','oracle_body':'真实物体中心（特权参考）'}
cases={}
for r in rows:
    key=(int(r['task']),int(r['episode']))
    assert r['method'] not in cases.setdefault(key,{})
    cases[key][r['method']]=float(r['translation_mae'])
assert len(cases)==70 and all(set(v)==set(arms) for v in cases.values())
lines=['# 抓取前，位置估计对已训练动作头还有多少帮助？','',
       '用 308 条原始 clean 示范拟合一个小的线性修正，只预测原生动作与专家平移命令的差。训练侧视觉位置逐示范交叉拟合。下表在另 70 条独立 clean 示范计分，各取实际首次抓取前 16 步的一个观察。保留原动作头。','',
       '| 输入 | 四步平移 MAE | 正确 DINOv2 的等权任务差 [95% 区间] | DINOv2 较优的示范 |',
       '|---|---:|---:|---:|']
rng=np.random.default_rng(20261204)
boots=rng.integers(10,size=(10000,10))
pair=[]
for m,name in arms.items():
    d={k:v['dino']-v[m] for k,v in cases.items()}
    task_mean=np.array([np.mean([v for (t,e),v in d.items() if t==task]) for task in range(10)])
    low,high=np.quantile(task_mean[boots].mean(1),[.025,.975])
    avg=receipt['action_mae'][m]
    pair.append(dict(reference=m,mae=avg,episode_delta=np.mean(list(d.values())),task_delta=task_mean.mean(),
                     lower=low,upper=high,improved=sum(x<0 for x in d.values())))
    stat=f'{task_mean.mean():+.6f} [{low:+.6f}, {high:+.6f}]' if m!='dino' else '—'
    count=f"{pair[-1]['improved']}/70" if m!='dino' else '—'
    lines.append(f'| {name} | {avg:.6f} | {stat} | {count} |')
result=('通过预先约定的 clean 动作条件，仍需独立验证执行时如何识别抓取阶段。' if receipt['passed']
        else '未同时优于全部预先固定的对照。本修正不进入直接闭环。')
lines+=['',result,'',
        '负差代表 DINOv2 的平移误差较低。区间以任务为单位重采样。本体与原生四步动作在所有线性读出中相同。位置来源只在读出输入之间变化，每个读出独立在相同训练示范上拟合。新增机器人 rollout 为 0。','',
        '[逐窗结果](cases.csv) · [逐任务结果](tasks.csv) · [训练和对照协议](../protocol.md)']
(out/'findings.md').write_text('\n'.join(lines)+'\n')
with (out/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=pair[0]);w.writeheader();w.writerows(pair)
