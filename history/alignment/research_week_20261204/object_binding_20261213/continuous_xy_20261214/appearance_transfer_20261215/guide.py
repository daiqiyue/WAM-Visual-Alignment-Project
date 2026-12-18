from manuscript import *
def guide():
    info=read('findings.json');q=read('audit.json');cost=read('cost.json')
    c,e,d=[contrast(v)for v in ['clean','edited','edited_minus_clean']]
    x,y=contrast('edited',1),contrast('edited',2)
    def count(z,k):return f"{p(z,k)} ({n(z[k])}/{n(z['n'])})"
    def pair(v,label):
        r=contrast(v);s=contrast(v,1)
        assert r['continuous']==s['continuous']
        return f"| {label} | {count(r,'continuous')} | {count(r,'kernel')} | {count(s,'kernel')} | {r['wins']} / {r['losses']} |"
    counts='\n'.join(pair(v,name)for v,name in zip(V,['干净图像','光照','桌面材质','传感器','三种扰动']))
    raw=''
    for t,title_zh in zip(T,['两个杯子','杯子和布丁','汤罐和奶酪','汤罐和酱料','两个摩卡壶','奶酪和黄油']):
        a,b,j=[get('by_task.csv',task=t,part=v)for v in ['clean','edited','edited_minus_clean']]
        raw+=f"| T{t} {title_zh} | {pp(a['pp'])} | {pp(b['pp'])} | {pp(j['pp'])} | {b['wins']} / {b['losses']} |\n"
    if info['criterion']:
        answer='两项区间下限都大于零，满足了这套自建测试预先指定的额外收益标准。这个结论仅限本轮生成器、六个固定任务和已有模型。'
    elif float(d['upper'])<0:
        answer='模型在扰动下的相对优势比干净时小，未通过额外鲁棒性检验。'
    else:
        answer='本轮未通过额外鲁棒性检验。无法确认相对优势在视觉变化时更大。'
    verdict='在自建新外观下，连续修正相对强基线带来了平均闭环收益。'if float(e['lower'])>0 else '本轮没有确认连续修正在扰动下相对强基线的正向优势。'
    matched='把修正量用回对应场景，在本次试验中表现更好。'if float(x['lower'])>0 else '这次无法确认将修正量用于对应场景是否更好。'
    g=get('swap/matching_summary.csv',part='edited')
    h=get('wrist_summary.csv',view='edited',refs='all')
    xgeo=get('geometry_paired.csv',part='edited',metric='xy_mm2',first='continuous',second='kernel')
    pr=read('replay.json')
    assert len(pr['outputs'])==24 and q['count']==18432
    body=f"""# 物体位置修正能否提高视觉扰动下的控制表现

2026 年 12 月 15 日 · 新外观配对实验 · 主对照和交换诊断均已完成

[英文研究稿](study.pdf) · [交互式案例](dashboard.html) · [完整差值表](all_comparisons.csv) · [复算说明](REPLAY.md)

**主要发现**　{verdict}干净环境的差值为 {pp(c['pp'])} 个百分点，扰动下为 {pp(e['pp'])} 个百分点。主检验将后者减去前者，得到 **{ci(d)} 个百分点**。{answer}

## 先看最严格的对照

上一轮固定外观下，Continuous 对 Equal 高 8.90 个百分点，对更强的 Kernel 高 3.30 个百分点。与 Kernel 的干净差为 3.65 个百分点。这次在生成新图片前就固定了 Continuous 和 Kernel，全程使用原参数。我们单独检查新结果，保留旧表和结论。

| 条件 | Continuous | Kernel | 交换修正（诊断） | 仅 Continuous / 仅 Kernel 成功 |
|---|---:|---:|---:|---:|
{counts}

![主比较差值](effects.png)

- 扰动下的配对差为 {ci(e)}，干净差为 {ci(c)}，单位均为百分点。原始成功净差为 {int(e['wins'])-int(e['losses']):+d} 次。
- 预先规定两项 95% 区间的下限都要高于零，分别为扰动下的差值、扰动差减干净差。主检验的区间由 20,000 次整组重采样得到，使用 32 个组均值计算的 t 区间为 [{pp(d['t_low'])}, {pp(d['t_high'])}]。
- 六个任务中，Continuous 在 {e['pos_tasks']} 个任务的扰动成功率上占优。逐个去掉任务，主检验差值在 {pp(d['loo_task_min'])} 到 {pp(d['loo_task_max'])} 个百分点之间。任务和两套模型划分固定，不能据此推断任意新任务上的结果。

| 任务 | 干净差 | 扰动差 | 扰动差减干净差 | 扰动胜 / 负 |
|---|---:|---:|---:|---:|
{raw}
每个任务有 256 对干净执行和 768 对扰动执行。差值均为 Continuous 减去 Kernel，单位为百分点。上表胜负只数成败不同的配对。

**事后跨轮核对**　与上一轮强基线比较，六个任务的胜负方向相同。新一轮 T1 和 T5 分别净增 50 次和 81 次，其余四个任务合计净减 15 次。两轮主差值碰巧均为 −0.35 个百分点，因为上一轮 152 − 3 × 56 和本轮 116 − 3 × 44 都等于 −16。两轮的原始计数、外观和统计区间不同。\n\n## 方法具体做了什么

两路相机在开局时各提供一张图。冻结的 DINOv2 提供局部特征，用相机几何找到物体周围的候选位置。Kernel 利用双相机描述符直接回归平面位置。Continuous 从两个已有定位头的平均位置出发，结合直接回归、先验和定位不确定性等七项信息修正平面坐标。修正会按腕部距离改变示范目标，每八个命令根据实测腕部位置更新控制。两种方法在同一输入上使用同一示范、高度、夹爪时序、起点和终止规则。控制后的实际状态可以分开。

沿用 186 条干净 LIBERO-10 训练示范和两套互补划分。两套划分共享训练示范。此前的 42 条验证示范未加入训练。本轮没有新拟合和模型选择。两种方法都用到了位置标签，因此这个实验不能估计有标签相对完全没有标签的收益。

## 外观变化怎么产生

![三种新外观](new_views.png)

32 组参数，每组覆盖 6 个任务、每任务 4 个新物理起点。每个起点有干净图像和三种独立施加的视觉变化。两盏灯的方向与颜色、桌面上的周期纹理和外部相机噪声分布都由预定种子生成。腕部图像不加传感器噪声。通过检查模拟器物理状态与相机姿态确认渲染没有改变物体几何。每组的任务、起点、两套模型划分和各种外观一起抽样。

这套测试使用 LIBERO 原始物理任务和自建的视觉条件，不能作为官方 LIBERO-Plus 成绩。旧实验、正式协议、预留的 306 个案例均未修改，未使用预留案例。本轮控制器使用示范迁移，不能直接推论 Cosmos 动作专家会有同样改善。

## 位置修正是否需要和场景匹配

令修正量等于 Continuous 与 Kernel 的完整平面坐标差。在相同任务、外观组、划分和扰动条件内，把另一开局的整组修正加到当前 Kernel 预测。所有修正量各使用一次，大小和跨物体的相关结构得以保留。交换前就固定配对规则和验证方式。该对照需要第二个测试场景，只供诊断，任何测试图片都未用于训练。

扰动下，匹配场景的 Continuous 对交换对照为 {x['wins']} 胜、{x['losses']} 负，差 {ci(x)} 个百分点。交换对照相对 Kernel 为 {ci(y)}。{matched}错配可能产生不合理的布局，因此不能把交换造成的损失全算作改进量。实际相对基线的收益要直接看 Continuous 减 Kernel。

![交换对照](swap_effects.png)

物体平面均方误差从 Kernel 的 {fp(xgeo['second_mean'])} 到 Continuous 的 {fp(xgeo['first_mean'])} mm²。交换与匹配的误差差值为 {fp(g['swap_minus_own'])} mm²。每组四个开局共三种两两配对，穷举它们得到的平均几何差值为 {fp(g['mean_other_minus_own'])} mm²，另外两种配对未执行模拟。腕部目标误差的交换差值为 {fp(h['path_gap'])} mm²，其中共同映射项 {fp(h['common'])}，映射变化项 {fp(h['varying'])}。英文稿第 6 节推导了这两项。几何误差本身不能决定任务成败。

## 如何核查结果

- [逐个物理起点查看](dashboard.html) 可选择任务、视觉条件、对照、外观组、物理槽位及模型划分。图像为外部相机初始观测，未录制整段视频。
- [预定协议](protocol.md) · [交换对照补充协议](swap/plan.md) · [逐任务结果](by_task.csv) · [逐组结果](by_block.csv) · [动作核验](verification.json) · [独立统计核验](audit.json) · [复算清单](replay.json) · [实际资源记录](cost.json)
- 共 768 个独立物理开局，主比较 12,288 次模拟，交换诊断 6,144 次。18 次技术性重复检查不计分。重算 {n(q['controls'])} 条控制指令，并在干净的临时目录重算 {len(pr['outputs'])} 项结果，文件逐字节一致。复算从冻结网格和执行记录开始。
- Slurm 累计分配 {cost['allocated_cpu_core_h']:.2f} CPU 核小时和 {cost['allocated_gpu_h']:.3f} GPU 小时，包括本轮失败与重试，另记最后的私有归档。最初像素检查读错了配置层级，交换预测第一次写入时遇到数组转 JSON 错误。原记录和修正均保留，未重跑有效策略失败。未公开发布或写入课程共享区。

**下一步判断**　保持这批模型与结果冻结。若目标是判断位置监督本身的贡献，下一项对照应固定图像特征、动作控制和训练示范，直接检验位置标签的增量价值。当前两种方法均用位置标签，单纯扩大这套自建评测的分母无法回答这个问题。
"""
    with (D/'README.md').open('x')as f:f.write(body)
    print('guide bytes',len(body.encode()))
if __name__=='__main__':guide()
