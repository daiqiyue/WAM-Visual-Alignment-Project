"""Write a concise readback of the fixed opening-action comparison."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

out=Path(sys.argv[1])
def rows(filename):
    with (out/filename).open() as f:
        return list(csv.DictReader(f))
def label(arm):
    return {'contact_native_15k':'无新增空间对齐','joint_current_kv':'V-JEPA2 空间对齐',
            'mean_none':'无新增均值对齐','mean_task':'任务均值','mean_teacher':'图像教师均值'}[arm]
names={'Light Conditions':'光照','Background Textures':'背景','Sensor Noise':'传感器'}
groups=rows('categories.csv')
cases=rows('per_case.csv')
contrasts=rows('contrasts.csv')
lines=['# 同一初始状态下，第一段动作有多大变化','',
       '比较 clean 与相同任务和初态编号的 Plus 开局。下表的平移差与旋转差，先对每例实际发出的前 8 步、对应 3 个控制维度取平均绝对差，再对该类配对取中位数。数值使用环境控制命令的标度。','',
       '| 策略 | 扰动 | 物理开局匹配 | 平移差 | 旋转差 | 夹爪指令改变 | 闭环成功 |',
       '|---|---|---:|---:|---:|---:|---:|']
for g in groups:
    n=int(g['eligible'])
    t=f"{float(g['translation_median']):.5f}" if n else 'unavailable'
    rot=f"{float(g['rotation_median']):.5f}" if n else 'unavailable'
    lines.append(f"| {label(g['arm'])} | {names[g['category']]} | {n}/{g['cases']} | {t} | {rot} | {g['different_gripper']}/{n} | {g['ood_successes_all']}/{g['cases']} |")
lines.extend(['','### 按开局和相机核对',''])
for arm in sorted({r['arm'] for r in cases}):
    subset=[r for r in cases if r['arm']==arm and r['eligible']=='True']
    starts=defaultdict(lambda:defaultdict(list))
    for r in subset:
        starts[r['clean']][r['category']].append(float(r['translation_MAE']))
    matched=[s for s in starts.values() if len(s['Background Textures'])==len(s['Light Conditions'])==2]
    larger=sum(mean(s['Background Textures'])>mean(s['Light Conditions']) for s in matched)
    sensor=[r for r in subset if r['category']=='Sensor Noise']
    only_external=sum(r['external_changed']=='True' and r['wrist_changed']=='False' for r in sensor)
    lines.append(f"- {label(arm)}在 {larger}/{len(matched)} 个开局中，两种背景扰动的平均首块平移差大于两种光照扰动。传感器扰动中，{only_external}/{len(sensor)} 例只有外部相机的首帧像素发生变化。")
lines.extend(['','### 同案例的策略对照','','下表只使用开局通过物理配对的案例。动作更接近 clean 指首块平移平均绝对差严格变小。','','| 候选相对对照 | 扰动 | 动作更接近 clean | 其中候选独有成功 | 其中对照独有成功 | 全部候选独有成功 / 对照独有成功 |','|---|---|---:|---:|---:|---:|'])
for a,b in sorted({(r['control'],r['candidate']) for r in contrasts}):
    for cat in names:
        rs=[r for r in contrasts if r['control']==a and r['candidate']==b and r['category']==cat and r['eligible']=='True']
        lower=[r for r in rs if float(r['translation_MAE_delta'])<0]
        def count(rs,d):
            return sum(int(r['ood_outcome_difference'])==d for r in rs)
        lines.append(f'| {label(b)} / {label(a)} | {names[cat]} | {len(lower)}/{len(rs)} | {count(lower,1)} | {count(lower,-1)} | {count(rs,1)} / {count(rs,-1)} |')
lines.extend(['','一次训练 seed，10 个任务，原来就已暴露的视觉扰动开发子集。图像与状态的逐字节核对只覆盖开局。控制命令由同一开局生成，第 8 步之后策略会根据新的观测重规划。该诊断不能定位整条轨迹的失败原因。','','[逐例动作与结局](per_case.csv) · [逐例策略差](contrasts.csv) · [输入来源及哈希](summary.json)'])
with (out/'findings.md').open('x') as f:
    f.write('\n'.join(lines)+'\n')
