"""Summarize frozen localization on unaltered policy trajectories."""
import csv,json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
groups={};inputs={}
for job in sys.argv[1:]:
    d=HERE/('GPU_'+job); receipt=json.loads((d/'completed.json').read_bytes())
    from hashlib import sha256
    assert sha256((d/'cases.csv').read_bytes()).hexdigest()==receipt['cases_sha256']
    assert sha256((d/'action_hashes.csv').read_bytes()).hexdigest()==receipt['action_hashes_sha256']
    with (d/'cases.csv').open() as f:groups[receipt['group']]=list(csv.DictReader(f))
    inputs[receipt['group']]=receipt
assert set(groups)=={'clean','plus'}
folder=HERE/('result_'+'_'.join(sys.argv[1:]));folder.mkdir(exist_ok=True)
output=[]
for s,data in groups.items():
    for step in (32,64,128):
        for condition in ('all','moved_at_most_2cm','moved_more_than_2cm','eventual_success','eventual_failure'):
            for model in ('position_prior','memory','dino','memory_shuffled','dino_shuffled'):
                part=[r for r in data if int(r['step'])==step and r['model']==model]
                if condition.startswith('moved_'):part=[r for r in part if (float(r['moved_cm'])>2)==(condition=='moved_more_than_2cm')]
                if condition.startswith('eventual_'):part=[r for r in part if (r['outcome'].lower() in ('true','1'))==(condition=='eventual_success')]
                error=np.array([float(r['cm']) for r in part])
                output.append(dict(group=s,step=step,condition=condition,model=model,observations=len(error),
                    mean_cm=error.mean() if len(error) else '',median_cm=np.median(error) if len(error) else '',
                    within_2cm=int(sum(error<=2)),within_search_xy=sum(r['within_grid']=='True' for r in part)))
with (folder/'groups.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=output[0]);w.writeheader();w.writerows(output)
lines=['# 策略自己执行后，固定定位器还能看到什么','',
'每条原始 v184 策略轨迹原样重放前 128 步。20 个 clean 和 40 个背景起点共 180 个观察的原始八步动作块逐字节复现。根据归档动作独立前进后，clean 与背景可以处于不同物理状态。定位对象由训练示范的第一个抓取对象固定。','',
'| 数据 | 物理步 | 对象分组 | 观察数 | 位置先验 cm | 原生 cm | DINOv2 cm | DINOv2 在 2 cm 内 |','|---|---:|---|---:|---:|---:|---:|---:|']
for s in ['clean','plus']:
    for step in (32,64,128):
        for condition,name in [('all','全部'),('moved_at_most_2cm','距起始位置 ≤2 cm')]:
            parts={r['model']:r for r in output if (r['group'],r['step'],r['condition'])==(s,step,condition)}
            d=parts['dino'];n=d['observations']
            vals=[f"{parts[m]['mean_cm']:.3f}" if n else 'unavailable' for m in ('position_prior','memory','dino')]
            lines.append('| '+' | '.join([s,str(step),name,str(n),*vals,f"{d['within_2cm']}/{n}" if n else 'unavailable'])+' |')
lines+=['','若物体已被抬起或搬离搜索区，固定桌面高度及首次抓取任务位置会导致较大误差。位置、物体移动及最终成败都未进入冻结定位器。分组是诊断，所测时刻没有替换原动作或累计新成功率。',
'','[完整分组](groups.csv) · [冻结方案](../plan.md)']
# Each comparison uses the same physical snapshot. Resample whole tasks.
rng=np.random.default_rng(20261204)
contrasts=[]
for group, records in groups.items():
    center=[r for r in records if int(r['step'])==64]
    for condition in ('all','moved_at_most_2cm','eventual_failure'):
        vals={}
        for r in center:
            if condition=='moved_at_most_2cm' and float(r['moved_cm'])>2:
                continue
            if condition=='eventual_failure' and r['outcome'].lower() in ('true','1'):
                continue
            key=(int(r['task']),r['case'])
            vals.setdefault(key,{})[r['model']]=float(r['cm'])
        if not vals:
            continue
        for ref in ('position_prior','memory','dino_shuffled'):
            d={k:row['dino']-row[ref] for k,row in vals.items()}
            by_task=np.array([np.mean([v for (t,c),v in d.items() if t==task]) for task in sorted({k[0] for k in d})])
            bootstrap=by_task[rng.integers(len(by_task),size=(10000,len(by_task)))].mean(axis=1)
            contrasts.append(dict(group=group,step=64,subset=condition,reference=ref,observations=len(vals),
                                  tasks=len(by_task),mean_cm=np.mean(list(d.values())),task_equal_cm=by_task.mean(),
                                  lower_cm=np.quantile(bootstrap,.025),upper_cm=np.quantile(bootstrap,.975),
                                  dino_better=sum(x<0 for x in d.values())))
with (folder/'paired_step64.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=contrasts[0]);writer.writeheader();writer.writerows(contrasts)
lines+=['','在预先指定的第 64 步，以下差值以任务等权，负值代表 DINOv2 定位误差较低。区间按任务整体重采样。','',
        '| 环境 | 对象分组 | 与原生差 cm | 95% 区间 cm | DINOv2 较准的快照 |',
        '|---|---|---:|---:|---:|']
for r in contrasts:
    if r['reference']=='memory':
        lines.append(f"| {r['group']} | {r['subset']} | {r['task_equal_cm']:+.2f} | [{r['lower_cm']:+.2f}, {r['upper_cm']:+.2f}] | {r['dino_better']}/{r['observations']} |")
lines+=['','[第 64 步全部逐对比较](paired_step64.csv)']
(folder/'findings.md').write_text('\n'.join(lines)+'\n')
print(folder)
