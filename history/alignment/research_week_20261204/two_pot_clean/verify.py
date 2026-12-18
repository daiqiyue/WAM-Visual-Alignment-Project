"""Read back the recorded physical samples and the score sources independently."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path(sys.argv[1])
def read(p):
    return json.loads(Path(p).read_bytes())
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

result=read(out/'completed.json')
assert (out/'accounting.txt').read_text().startswith(result['job']+'|COMPLETED|')
assert sha(out.parent/'plan.json')==result['plan_sha256']
assert sha(out/'stages.csv')==result['stages_sha256']
plan=read(out.parent/'plan.json')
assert all(sha(p)==h for p,h in plan['source_hashes'].items())
with (out/'stages.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==8
fig,axes=plt.subplots(1,2,figsize=(9.3,3.3),sharey=True,layout='constrained')
for case,ax in zip(('clean_t08_i07','clean_t08_i08'),axes):
    for arm,label,color in [('parent','Common start','#475569'),('mean_none_20k','20k continuation','#176b88')]:
        src=result['traces'][arm+'/'+case]
        assert sha(src['path'])==src['sha256']
        body=read(src['path']);samples=body['samples'];steps=len(samples)-1
        lines=[r for r in rows if r['arm']==arm and r['case']==case]
        assert len(lines)==2 and all(r['steps']==str(steps) for r in lines)
        goals=np.asarray([s[-1] for s in samples])
        expected=plan['cases'][case]['success'] if arm=='mean_none_20k' else plan['cases'][case]['parent']['success']
        assert np.flatnonzero(goals.all(1)).tolist()==([steps] if expected else [])
        assert goals[:,2].all()
        if arm=='mean_none_20k':assert src['initial_sim_max_delta']==0.
        for r in lines:
            pot=r['pot'];idx=body['subjects'].index(pot)
            z=np.array([s[2][idx][2] for s in samples])
            ids=np.flatnonzero(goals[:,body['goals'].index(['on',pot,'flat_stove_1_cook_region'])])
            assert (str(ids[0]) if len(ids) else '')==r['first_on_stove']
            assert np.isclose(z.max()-z[0],float(r['max_rise_metres']))
            if pot=='moka_pot_1':
                ax.plot(np.arange(steps+1),100*(z-z[0]),label=label,color=color,linewidth=1.5)
                if len(ids):
                    i=ids[0];ax.scatter(i,100*(z[i]-z[0]),s=38,marker='o',color=color)
    ax.set(title='Initial state '+case[-1],xlabel='Executed environment steps',xlim=(0,520))
    ax.grid(alpha=.18)
axes[0].set_ylabel('Pot 1 height above initial position (cm)')
axes[0].legend(frameon=False)
fig.suptitle('Clean two-pot task · markers show first placement on the stove')
fig.savefig(out/'pot1_height.png',dpi=170);plt.close(fig)
(out/'findings.md').write_text('''# 双摩卡壶任务的 clean 失败发生在哪一步

使用任务 8 的两个固定 clean 开局。20k 基线的两条已执行动作序列在 CPU 上重放，预热后模拟器状态最大绝对差均为 0，成功与超时及其终止步数与原评测一致。共同起点复用之前核验的两条物理轨迹。以下步数来自接触记录及任务本身的放置谓词。

| 开局 | 策略 | 2 号壶首次上炉 | 1 号壶首次持续双指闭合接触 | 1 号壶最高抬升 | 1 号壶首次上炉 | 结果 |
|---|---|---:|---:|---:|---:|---|
| 7 | 共同起点 | 190 | 302 | 12.42 cm | 364 | 成功 |
| 7 | 20k 基线 | 194 | 302 | 11.84 cm | 368 | 成功 |
| 8 | 共同起点 | 196 | 319 | 14.22 cm | 398 | 成功 |
| 8 | 20k 基线 | 193 | 321 | 12.21 cm | 未达到 | 520 步超时 |

在失败的 8 号开局，2 号壶已上炉且保持到终点。1 号壶被抬起，放置条件在整条轨迹都未满足。四条轨迹的炉灶均从开始到结束保持开启。该诊断定位了一个 clean 失败的物理阶段，没有确定哪一项训练损失或视觉特征导致这次放置偏差。

[物体高度轨迹](pot1_height.png) · [逐壶数据](stages.csv) · [源动作与哈希](../plan.json) · [实际算力](accounting.txt)
''')
print('Verified all four physical trajectories and eight pot records.')
