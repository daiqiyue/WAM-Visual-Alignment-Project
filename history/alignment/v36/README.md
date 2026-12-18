# 当前语义特征的动作读取

上一阶段七个20k模型共完成980条有效rollout。最高OOD为时间阶段70/120，无对齐为68/120；差异不足以证明可信收益，梯度投影也没有改善控制。[完整结果](../v35/all_seven_findings.md)

本实验检查一个不同问题：在辅助loss之外，动作能否有效读取当前语义特征。它是本项目的新改编，不是原S-VAM、AGRA或Robust-WAM的完整复现。

两支保留Cosmos、原DiT4DiT动作专家、action/video rank8 LoRA和已有八份多层memory。一个共享小模块将392个当前语义tokens映射为2048维，添加到每份memory的T0位置；未来392个tokens在这一步融合操作中逐位保留。视频参数后续训练仍可能改变当前和未来表示。

- `online_current`：冻结Theia编码当前外部/腕部RGB，得到两个14×14 patch网格，按原相机列顺序拼接。它在执行时保留Theia，必须计算在线教师成本。
- `distilled_current`：从同一次当前RGB＋未来噪声视频前向的H17当前tokens，通过已有对齐projector得到768维预测特征。它在执行时保留这个小projector，无需在线Theia。

两支的特征来源均停止动作分支的反向梯度，读取器结构和初始化相同：LN768→Linear128→SiLU→Linear2048，最后一层零初始化，共364,160个参数。原H17 Theia对齐loss仍更新视频LoRA和projector，原动作与视频目标保留。新模块只读取当前信息，不能接收真实未来RGB、状态或动作。

原Theia patch loss沿用既有RGB offsets[0,2]的标签接口，真实未来只进入辅助损失。新读取路径本身仅使用T0；它不是S-VAM的自生成未来蒸馏。保留原多层和未来接口不等于已经完成与S-VAM的组合训练，该组合尚未运行。

Theia提供机器人学习用backbone特征的依据见[官方接口](https://github.com/rai-opensource/theia)和[原论文](https://proceedings.mlr.press/v270/shang25a.html)。这不保证本项目在LIBERO-Plus上获益。

只读GPU资格作业7071726已完成：20个clean训练窗口、两种来源，共40条记录；C0 memory、物理动作与FM loss逐位一致，未来memory不变，新读取器梯度有限非零，参数未更新。当前特征提取中位时间为在线Theia14.3ms、学生projector0.38ms；这不是完整策略延迟。仅额外读取器序列化已测，全训练checkpoint恢复由下一项资格检查验证。

训练资格包括四个独立C0的16步运行（native、旁路、两支新方法），再对两支分别进行固定四窗口128步拟合。比较native与旁路的原参数、优化器、RNG与全部更新字段；每次运行检查完整保存恢复后的下一步及原生动作采样。只有全部成功，两支5000步pilot才可启动。

Pilot分别独立从C0开始，保留308个clean LIBERO-10训练episodes和71个保留episodes的142个验证窗口。学习率1e-5，AdamW，batch1，Theia cosine权重0.1、层17，原视频目标和动作归一化不变。每1000步保存多个锁定checkpoint，5000端点预先固定。先检查真实拟合与成本，再决定延长或闭环对比；不会自动启动20k或三seed实验。

相同结构帮助解释特征来源，但不能把额外在线编码器与计算开销的系统差异解释为单一loss效果。已有20k结果仅作上下文，若评测5k模型，需要匹配训练预算，不能混称同预算。

所有后训练图像来自原始clean LIBERO，没有LIBERO-Plus图像、扰动算子或针对评测环境的增强。发布C0见过libero_all；冻结教师来自既有预训练资产。代码与小日志位于个人scratch，checkpoint和资产位于课程共享目录，整个共享目录上限400GB。

[实时状态](STATUS.md) · [只读记录](probe_result.json) · [资格计划](training_qualification_plan.json) · [Pilot计划](training_plan.json) · [Slurm作业](jobs.json)

训练资格现已实际完成，完整结果见[资格实测](qualification_report.md)。320次主更新、12次恢复探针通过；后续5k pilot状态以实时状态页为准，不以提交成功视作训练完成。

同预算闭环预案已预先固定[40个开发案例](closedloop_pilot_protocol.md)，旧基线/Theia的5k端点已核对哈希。该预案尚未提交，不代表新增rollout已经完成。

[执行GPU检查](execution_checks.md)已完成，两支训练到评测模式的物理动作逐位一致。CPU后续执行器7073872已实际启动，按[冻结计划](continuation_plan.json)等待两支5k端点与统一审阅，先一个基线分片，再展开其余开发比较；最多160条，不自动加训。

在线Theia的首个1000步验证和锁定checkpoint已实际完成：[数值与固定曲线快照](online_01000_milestone.md)。对齐目标改善、动作验证约不变，固定5k训练与后续配对闭环继续，不据此改配置。

两支共同1000步验证及锁定checkpoint已保存：[同窗口比较](both_01000_milestone.md)。两支对齐目标改善，但动作验证均未改善，继续预锁定5k，不自动改配置。

[2000步真实使用检查](readout_use.md)已完成：两支均20/20观察动作变化，BF16融合的逐元素变化比例中位5.44%/8.60%。0更新、0rollout，不作为控制收益，不改精度或残差尺度。

两支固定5000步已真实完成，锁定checkpoint/latest全状态一致，四模型同预算闭环已提交首个基线分片。[完整训练端点与推进](training_endpoints.md)。独立调度解析适配层已修复原输出分隔符检查，冻结模型和评测协议不变。
