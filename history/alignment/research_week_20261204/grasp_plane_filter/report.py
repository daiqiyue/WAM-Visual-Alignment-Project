"""Report task-level paired localization evidence from the complete fixed cohort."""
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
d=HERE/'results'
with (d/'summary.csv').open() as f:
    rows={(r['group'],r['model']):r for r in csv.DictReader(f)}
with (d/'cases.csv').open() as f:
    data=list(csv.DictReader(f))
groups=('validation','clean','plus')
labels={'task_center':'同任务固定位置','pose_filtered':'本体与时间','memory_raw':'原生视觉直接投影','memory_filtered':'原生视觉修正','dino_raw':'DINOv2 直接投影','dino_filtered':'DINOv2 修正','dino_shuffled':'同任务错配 DINOv2 修正'}
lines=['# 用外部相机和任务高度估计抓取位置','',
 '训练只用了 308 条 clean 示范，每条训练示范的预测来自排除它自己的拟合。冻结后在 70 条独立 clean 示范，以及 20 个历史开局的 clean 和两种背景画面上计分。每格是三维距离的均值（cm），括号内是距离不超过 2 cm 的例数。','',
 '| 输入 | Clean 验证（70） | 开发 clean（20） | 开发背景（40） |','|---|---:|---:|---:|']
for m,label in labels.items():
    cells=[f"{float(rows[s,m]['mean_cm']):.2f} ({rows[s,m]['within_2cm']}/{rows[s,m]['n']})" for s in groups]
    lines.append('| '+' | '.join([label]+cells)+' |')
lines+=['','配对差按任务等权，负值表示 DINOv2 更接近目标。95% 描述性区间按十个任务整组重采样 10,000 次，保留同物理起点的两个背景。','',
        '| DINOv2 修正减去参照（cm） | 验证 | 背景 |','|---|---:|---:|']
draws=np.random.default_rng(7).integers(10,size=(10000,10))
contrasts=[]
for m in ('pose_filtered','memory_filtered','dino_shuffled'):
    cells=[]
    for s in ('validation','plus'):
        by_m={a:{r['case']:r for r in data if r['group']==s and r['model']==a} for a in (m,'dino_filtered')}
        diff=np.array([np.mean([float(r['cm'])-float(by_m[m][case]['cm']) for case,r in by_m['dino_filtered'].items() if int(r['task'])==t]) for t in range(10)])
        low,high=np.quantile(diff[draws].mean(1),[.025,.975])
        cells.append(f'{diff.mean():+.2f} [{low:+.2f}, {high:+.2f}]')
        contrasts.append(dict(suite=s,reference=m,mean_cm=diff.mean(),low=low,high=high))
    lines.append('| '+' | '.join([labels[m]]+cells)+' |')
lines+=['','三个在训练集拟合的标量增益都取到上界 1。修正的有效变化来自按 clean 训练分布限制修正长度。教师在背景下优于相同滤波的原生视觉，仍略逊于仅使用本体与时间的定位。未通过预先固定的筛查条件。这里的定位对象是物体 body 原点，抓取前 16 步的离线筛选使用了事件标签。没有新增策略训练或闭环。','',
       '[预先固定的规则](../protocol.md) · [逐案例](cases.csv) · [逐任务](tasks.csv) · [冻结的 clean 参数](clean_fitted.json)']
(d/'findings.md').write_text('\n'.join(lines)+'\n')
(d/'contrasts.json').write_text(json.dumps(contrasts,indent=2)+'\n')
