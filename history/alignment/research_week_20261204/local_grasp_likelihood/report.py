"""Summarize paired errors at the episode/physical-start level."""
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
read=lambda path:json.loads(path.read_bytes())
digest=lambda path:sha256(path.read_bytes()).hexdigest()
LABELS={'position_prior':'任务位置先验','pose_filtered':'仅本体与时间','memory':'原生动作表示','dino':'DINOv2',
        'memory_shuffled':'原生表示，训练标签错配','dino_shuffled':'DINOv2，训练标签错配'}

def summarize(jobs):
    datasets={}; receipts={}
    parent=HERE.parent/'grasp_plane_filter/results/cases.csv'
    with parent.open() as f: baseline=list(csv.DictReader(f))
    for job in jobs:
        folder=HERE/('GPU_'+job); receipt=read(folder/'completed.json');stage=receipt['stage']
        assert digest(folder/'cases.csv')==receipt['cases_sha256'] and receipt['lock']==digest(HERE/'lock.json')
        with (folder/'cases.csv').open() as f: raw=list(csv.DictReader(f))
        cases={r['case']:r for r in raw if r['model']=='position_prior'}
        group={m:{} for m in LABELS}
        for r in raw:
            group[r['model']][r['case']]=(int(r['task']),float(r['cm']))
        for r in baseline:
            if r['group']==stage and r['model']=='pose_filtered':
                group['pose_filtered'][r['case']]=(int(r['task']),float(r['cm']))
        assert all(set(g)==set(cases) for g in group.values())
        for m in LABELS:
            np.testing.assert_allclose(np.mean([v for _,v in group[m].values()]),receipt['averages_cm'][m],rtol=0,atol=1e-10)
        datasets[stage]=group;receipts[stage]=receipt
    out=HERE/('report_'+'_'.join(jobs));out.mkdir(exist_ok=True)
    title={'validation':'Clean 验证','clean':'开发 clean','plus':'开发背景'}
    lines=['# 两个相机共同定位抓取目标','',
        '两相机观察同一个三维候选点，用当前位置附近的图块判断物体是否在那里。任务位置先验来自 clean 训练集，DINOv2 和原生动作表示分别在相同的局部网格拟合。每组单元格为三维误差均值 cm（距离不超过 2 cm 的样本数）。','',
        '| 表示 | '+' | '.join(title[s] for s in datasets)+' |','|---|'+'---:|'*len(datasets)]
    for m,label in LABELS.items():
        cells=[]
        for d in datasets.values():
            x=np.array([v for _,v in d[m].values()]);cells.append(f'{x.mean():.3f} ({sum(x<=2)}/{len(x)})')
        lines.append('| '+' | '.join([label]+cells)+' |')
    lines+=['','以下是 DINOv2 相对参照的三维误差差值（cm），负值表示 DINOv2 定位更准。每个任务等权，括号内为十个任务整组重采样 10,000 次的描述性区间。','',
            '| 参照 | '+' | '.join(title[s] for s in datasets)+' |','|---|'+'---:|'*len(datasets)]
    rng=np.random.default_rng(7);draw=rng.integers(10,size=(10000,10));contrasts=[]
    for control in ('pose_filtered','memory','dino_shuffled'):
        cells=[]
        for stage,d in datasets.items():
            delta=np.array([np.mean([v-d[control][k][1] for k,(t,v) in d['dino'].items() if t==i]) for i in range(10)])
            low,high=np.quantile(delta[draw].mean(1),[.025,.975])
            cells.append(f'{delta.mean():+.2f} ({low:+.2f}, {high:+.2f})')
            contrasts.append(dict(stage=stage,ref=control,mean=delta.mean(),low=low,high=high))
        lines.append('| '+' | '.join([LABELS[control]]+cells)+' |')
    if 'plus' in datasets and 'clean' in datasets:
        lines+=['','背景的 40 幅快照来自同一批 20 个物理起点。它们使用已有 clean 成功轨迹的动作到达抓取前 16 步，以便固定机器人与物体的状态。下面比较每个背景画面与其 clean 画面的定位误差。','',
                '| 表示 | 背景误差减 clean 误差（cm） | 背景更准 / 持平 / 更差 |','|---|---:|---:|']
        mapping=read(HERE.parents[1]/'v321_grasp_background_transfer/plan.json')['pairs']
        for m in ('memory','dino'):
            a=datasets['clean'][m];b=datasets['plus'][m];assert b.keys()==mapping.keys()
            diffs=np.array([v-a[mapping[k]][1] for k,(_,v) in b.items()])
            lines.append(f'| {LABELS[m]} | {diffs.mean():+.3f} | {(diffs<0).sum()} / {(diffs==0).sum()} / {(diffs>0).sum()} |')
    lines+=['','固定训练涵盖 308 条示范。70 条已标记的独立验证示范各出现一次，未标记的另一条没有进入计分。相机位姿由原始 clean 标定和当前本体计算。目标真值、画面分割及未来接触时刻只用于训练标签、评分与选择离线快照。该测量没有估计在线阶段或闭环成功率。','',
            '[预先固定的方法](../protocol.md) · '+' · '.join(f'[{title[s]}逐例](../GPU_{job}/cases.csv)' for job,s in zip(jobs,datasets))]
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    (out/'contrasts.json').write_text(json.dumps(contrasts,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    import sys
    summarize(sys.argv[1:])
