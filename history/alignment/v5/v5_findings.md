# v5：训练充分性与S-VAM未来分支闭环验证

更新时间 UTC 2026-10-28T17:25:37.570129+00:00。已完成120条新开发rollout、已有学习曲线恢复和CPU检查；无新训练、无v3 final补跑。

## 8,000步是否已有充分性证据？

没有已收敛/已平台化的证据。8000确实是每个seed的optimizer更新数，batch1、无梯度累积、两分支同时更新。三个seed在6000→8000的语义验证MSE仍下降5.18%–9.12%，几何下降5.25%–6.80%，改善覆盖多数独立验证episode；验证cos也上升。可说“训练目标能拟合、验证目标仍有进展”，不能说“蒸馏已充分”。仅有300固定训练目标/271episode、30验证目标/10episode，重复曝光不是新示范。

原论文已保存版本明确写50k蒸馏步；官方README示例则为语义10epoch、几何5epoch、batch2，脚本默认20epoch。缺少直接可比的原生成语料规模/训练batch信息，不能把步数比例当作双方训练量比例。

成本单列：seed0三段蒸馏作业累计471s/0.1308GPUh；seed1和seed2各488s/0.1356GPUh，总蒸馏0.4019GPUh。330保留目标的生成与教师提取三作业累计1458s/0.4050GPUh，另有已归档精度尝试308s/0.0856GPUh单列。仅优化循环、教师单独时间未记录，均不冒填；详细原始点和费用见[learning_progress.md](learning_progress.md)。

## 预测未来分支对闭环是否有净帮助？

以下全部来自固定旧开发集20案例、seed0；每个模型独立已训练5000次动作LoRA更新。三条件起点、初始观察和噪声规则一致，之后状态可自然分歧。native保持原模型；干预仅替换两预测分支T1–4，保留T0/在线当前参考/原视频，按时间和视角匹配RMS。

|模型|范围|native|重复预测当前|反转未来|
|---|---|---:|---:|---:|
|svam_cosmos|clean|10/10|10/10|10/10|
|svam_cosmos|plus|5/10|6/10|7/10|
|svam_cosmos|all|15/20|16/20|17/20|
|svam_structure_control|clean|10/10|10/10|10/10|
|svam_structure_control|plus|6/10|5/10|6/10|
|svam_structure_control|all|16/20|15/20|16/20|

原始逐例配对关系（同时保留两个方向）：

|模型|干预|native成功→干预失败|native失败→干预成功|净变化（成功数）|
|---|---|---|---|---:|
|svam_cosmos|repeat_predicted_current|无|task06_plus|+1|
|svam_cosmos|reverse_future_time|无|task06_plus, task09_plus|+2|
|svam_structure_control|repeat_predicted_current|task04_plus|无|-1|
|svam_structure_control|reverse_future_time|task04_plus|task06_plus|+0|

**本次有限测试未观察到native相对两种替换的净成功数收益。** 同结构对照的响应必须与S-VAM一起解释。净成功数相同不等于逐例一定相同，净优势也不等于普遍显著性；完整逐例表保留所有结果，未删除真实step-limit失败。一次seed、20个已暴露开发案例没有广泛独立确认的强度。干预可能引入输入分布变化，同结构对照只能部分约束解释。

|干预|S-VAM净成功数变化|同结构对照净变化|响应不同的案例|
|---|---:|---:|---|
|repeat_predicted_current|+1|-1|task04_plus, task06_plus|
|reverse_future_time|+2|+0|task04_plus, task09_plus|

两种模型对同一干预的响应不同。S-VAM在task06_plus经两种替换均由失败变成功，task09_plus仅反转变成功；对照在task04_plus经两种替换均由成功变失败，task06_plus仅反转变成功。没有S-VAM native成功而干预失败的案例。这不支持本次范围内已学未来输出的净控制优势，也不能据此推荐移除未来输入或按这20例重新选择模型。

![全部案例](figures/closedloop_all_cases.png)

## 实际动作与小残差

首8条命令由同一个初始观察与噪声生成，提供受控的动作变化；更长轨迹的共同前缀比较另列为state-confounded，不能当成全程同状态证据。数值是实际执行的控制命令单位，不是机械臂位移米/角度。

|模型|干预|首8条平移命令RMS变化均值|首8条旋转命令RMS变化均值|夹爪不同命令总数/160|
|---|---|---:|---:|---:|
|svam_cosmos|repeat_predicted_current|0.0008767|0.0003217|0|
|svam_cosmos|reverse_future_time|0.0008234|0.0002542|0|
|svam_structure_control|repeat_predicted_current|0.0008995|0.0003410|0|
|svam_structure_control|reverse_future_time|0.0005123|0.0001683|0|

融合前的38.37/0.20/0.60是context线性层各输入的贡献RMS，位于注意力和输出投影之前；不能直接当动作贡献。没有额外gate/scale。输出投影从零初始化后增长至非零，32个动作LoRA模块也被实际更新。原视频BF16先转FP32、加FP32残差，再转回动作头BF16。每模型20个native首chunk的测量：

|模型|实际BF16中改变的元素比例（均值/范围）|真残差RMS|转精度后的增量RMS|
|---|---:|---:|---:|
|svam_cosmos|53.36% / 45.07%–60.08%|0.042295|0.041647|
|svam_structure_control|54.39% / 45.83%–60.31%|0.043679|0.043146|

因此确有部分FP32变化在BF16转换后不可表示，也有大量元素真实改变；不能把“小RMS”或“部分量化吞没”单独宣布为故障根因。没有修改推理精度或放大残差。

辅助数据保存问题：续跑的本地capture标记复位导致首例smoke原始张量被下一例覆盖；晚复制的smoke_evidence是task01_clean重复副本。所有逐例统计/动作/视频、模型和v3/v4数据完整。CPU复现按实际张量哈希去重，不计重复副本，数量见evidence/precision_CPU_reproduction.json；覆盖问题已用实际构造函数最小复现并保存修复方案，未改锁定策略或重跑有效trial。见evidence/capture_restart_fix_plan.md。

反转条件的额外限制：CPU最小复现确认，两分支同时反转在RMS匹配前等于context行置换，注意力对此基本不变；逐时间RMS匹配又改变幅度。因此不能把reverse的零/非零结果单独解释成未来时间顺序无用/有用。这是干预可识别性限制，非已证实的decoder故障；实验协议保持原样。见evidence/fusion_permutation_CPU.json。整体融合的可表示变化比例也不能归因于未来分支本身。

## 能支持什么课程结论？

在这个Cosmos/DiT4DiT、rank8动作适配、固定LIBERO-10训练及Long视觉扰动子集的预算下，生成教师表示能学到，但额外控制鲁棒性转化未被广泛确认。v3中AGRA仍是有限正向信号，S-VAM/Robust对结构匹配对照没有明确OOD收益；v4的机制边界保留。v5补充了“8k未证明平台化”和这一次闭环依赖证据，不否定原方法在原架构/完整预算下的潜力。

每方法有自己匹配训练的动作LoRA，并非全部通过同一个未适配head评测；但它不是全参数或从零训练动作头，训练充分性/容量仍是限制。

## 下一步只保留一项，且本轮不启动

验证曲线仍明确改善，值得保留一次seed0蒸馏8000→最多12000更新的有限计划，保持语料/结构/教师/优化器不变，预计0.10–0.20 H100 GPUh，保守上限0.25GPUh。该计划只回答验证学习能否继续，未提交作业，也不捆绑新动作训练或大规模评测。若以后要比较更新后decoder的控制，需另行匹配动作适配，不能直接接入旧head当公平新策略。详见[conditional_next_step.md](conditional_next_step.md)。

## 证据与资源

截至最新Slurm记账，本轮已分配1.3039GPUh，上限5；最终准确值见evidence/progress.json。所有120条都有checkpoint/source/plan身份、初始状态、reset与逐chunk种子记录。没有额外checkpoint GPU补测或新训练。旧v3/v4证据哈希不变；人类标注数为0。未测曲线明确unavailable；未运行的续训保持not run。

[完整逐例CSV](svam_closedloop_ablation.csv) · [全部实际视频](review_gallery/index.html) · [方法差异](method_fidelity.md) · [英文报告草稿](course_report_draft.md)

![预定实际视频示例：task00_clean](review_gallery/example_task00_clean.png)

![预定实际视频示例：task01_plus](review_gallery/example_task01_plus.png)

![预定实际视频示例：task03_plus](review_gallery/example_task03_plus.png)

![预定实际视频示例：task05_plus](review_gallery/example_task05_plus.png)
