from pathlib import Path
import csv,json,re
D=Path(__file__).resolve().parent
def data(n):return json.loads((D/n).read_bytes())
def table(n):
    with open(D/n)as f:return list(csv.DictReader(f))
arms=table("five_arms.csv")
cost=data("cost.json")
r=[data(n) for n in ['verification.json','transfer/audit.json','projection/audit.json']]
assert sum(m['trials']for m in r)==30720 and sum(m['steps']for m in r)==8312533
assert all(m['max_command_error']==0 for m in r)
assert len(data('fresh_replay.json')['results'])==29 and len(data('supplement_replay.json')['results'])==14
a=(D/'intro_zh.md').read_text().strip()
a=a.replace('主实验已完成','主实验和两项补充对照均已完成')
a=a.replace('**结论**','[英文研究稿 PDF](study.pdf) · [网页版](study.html) · [离线逐例查看器](viewer.html) · [复核说明](REPLAY.md)\n\n**结论**')
a=a.replace('| +3.65 |','| +3.65 [2.15, 5.14] |')
a=a.replace('对比 Kernel，净增 152 次成功，六个任务中有四个占优。后者是更严格的对照。','对比直接回归 Kernel，378 胜、226 负，净增 152 次成功。六个任务中四个占优，T0 少成功 45 次、T6 少成功 11 次。把同一物理起点的两组模型和三种扰动合起来看，相对 Equal 有 334 个起点改善、84 个变差、350 个持平。相对 Kernel 依次为 210、142、416。\n\n与 Equal 比较时，扰动相对干净的额外差值通过了本面板预先约定的区间检验。')
a=a.replace('三个系统使用','三组主实验使用')
a=a.replace('训练沿用 186 条干净的 LIBERO-10 示范。','定位读出和轨迹库沿用 186 条干净的 LIBERO-10 训练示范，早期诊断涉及的 42 条验证示范不参与拟合。本轮保持模型固定。')
a=a.replace('一个值得继续检验的发现是，在','在')
a=a.replace('每个输入只更换移动物体的平面坐标。','先用原始定位头寻找六条最邻近的训练轨迹，再按历史训练成功频率选一条。每个输入只更换移动物体的平面坐标。越靠近物体的轨迹片段，受到该物体位置修正的影响越大。每八个动作根据实际腕部位置修正控制。')
a=a.replace('直接监督坐标','直接监督坐标')
keys=['equal','kernel','continuous','excluded','projected']
def show(r,k):
    x,n=int(r[k]),int(r['n'])
    return f'{100*x/n:.2f}% ({x}/{n})'
five='\n'.join('| '+name+' | '+' | '.join(show(r,k)for k in keys)+' |'for r,name in zip(arms,['原始图像','光照','背景纹理','传感器','三种扰动合计']))
a+=f"""

## 两个补充实验分别排查什么

以下问题在看到主实验结果后提出。先记录各自的对照方案和预测，再分别执行全部 6,144 条。五组共享同一批物理起点，不能把补充实验当成独立复现。

| 条件 | Equal | Kernel | Continuous 主方法 | Leave-out | Projected |
|---|---:|---:|---:|---:|---:|
{five}

**共享修正器是否需要本任务的定位标签？** Leave-out 只用其他五个任务的训练数据估计七个共享系数。各任务自己的定位头、先验和参考动作库仍然保留。它比 Kernel 多成功 178 次，384 胜、206 负，差 +3.86 个百分点 [2.73, 4.99]。比原始 Continuous 多 26 次，差 +0.56 [−0.04, 1.17]。证据支持去掉本任务的校准标签后仍有平均收益。两个版本的效果是否相等仍然未知，也不能称作零样本迁移。保留事前指定的 Continuous 作为主方法。

**是否只要给已有位置估计加权平均就够了？** Projected 对每个物体分别给原始头、Equal 和 Kernel 分配非负权重，总和为一。寻找在整条计划腕部轨迹上最接近 Continuous 的组合。这个过程只看图像预测，不看现场物体真值。实际执行时，Continuous 相比 Projected 在扰动下 221 胜、137 负，净增 84 次，差 +1.82 个百分点 [0.98, 2.67]。在干净图像上也高出 +2.15 [0.78, 3.52]。两者相减为 −0.33 [−1.89, 1.24]。这个实验检验的是一种具体的投影规则，其他混合策略的最高成功率仍未知。

![补充实验中的配对比较](additional.png)

**几何优势有多大？** 在预测和投影方案锁定后，允许事后分析使用真实坐标寻找几何上最好的加权组合。4,608 个扰动输入里，1,025 个（22.2%）的 Continuous 计划轨迹误差小于所有允许组合。早先的 3,139 个（68.1%）只与两个旧头的离散选择比较。两种检验的候选源和权重限制都不同。英文稿附录 A 给出了距离下界与数值容差。

在这 1,025 个输入里，Continuous 对 Projected 是 76 胜、29 负，净增 47 次。在其余 3,583 个输入里是 145 胜、108 负，净增 37 次。分组用到了真值，只用于解释。对比 Equal 的 774 次成败翻转里，甚至有 167 次由计划误差更大的一方获胜。不能用轨迹误差直接替代任务完成率。

## 如何核查

- [逐例查看器](viewer.html) 包含 6,144 个配对输入。可以按任务、外观、方法、胜负方向和起点编号筛选。图中是两张起始图像和每次反馈时记录的腕部高度。它不包含完整录像。
- [五组原始计数](five_arms.csv) · [逐项配对结果与区间](five_contrasts.csv) · [分任务结果](five_tasks.csv) · [几何统计](blend_summary.csv) · [按几何结果分组](projection_strata.csv)
- [主协议](protocol.md) · [事先指定的诊断](diagnostics.md) · [校准器标签实验](transfer/plan.md) · [混合几何对照](blend_plan.md) · [投影闭环对照](projection/plan.md)
- [主实验重算凭据](fresh_replay.json) · [两项补充重算凭据](supplement_replay.json) · [原始作业记录](charges.psv) · [成本](cost.json)

合计 30,720 次计分模拟，另有 30 次重复执行用于核对一致性。独立重算了 {sum(m['steps']for m in r):,} 个实际动作，最大绝对差为 0。两个空目录中的数值复算分别匹配 29 和 14 个文件的全部字节。复算从已有特征和仿真记录出发，没有重新训练或重跑全部物理模拟。

本轮 Slurm 分配共 {cost['cpu_h']:.2f} CPU 核小时和 {cost['gpu_h']:.3f} GPU 小时。GPU 用于提取冻结视觉特征。账单包括 {cost['states']['FAILED']} 条失败记录和 {cost['states']['CANCELLED']} 条取消记录，原因及处理见复核说明。既往模型拟合和最后的私有打包不计在内。本轮文件保存在个人 scratch，没有写入课程共享区。复现包内含受限图像、仿真数据和训练动作，只供内部核对。

## 下一步只检验一个问题

固定 Continuous 与 Kernel，不再调整这批案例上的模型。用预先指定、此前未使用的视觉配置与相同起点的干净图像配对，优先检验两组成功率差在扰动下是否比干净时更大。当前只支持这套示范迁移控制器在六个任务上的改进。尚未获得独立视觉配置上的证据，也不能外推到 Cosmos 动作专家或整个 LIBERO-Plus。
"""
for ref in re.findall(r'\]\(([^)]+)\)',a):assert (D/ref).is_file(),ref
with (D/'README.md').open('x')as f:f.write(a)
print('PASS written guide',len(a))
