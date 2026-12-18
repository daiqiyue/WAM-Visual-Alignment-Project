# v19：单因素可比范围

| Setting | Memory | Theia weight | Train / evaluation |
|---|---:|---:|---|
| v16 Memory baseline | 0.1 | 0 | 原seed0固定5000与40开发完成，复用 |
| v18 Memory+Theia | 0.1 | 1.741900182239548 | 原seed0固定5000与40开发完成，复用 |
| v19 lower weight | 0.1 | 0.1741900182239548 | 独立同C0；smoke终审通过；独立C0已完成固定5000及CPU终审，40开发完成：clean10/10、OOD17/30，低于匹配Memory21/30 |

目的只检查辅助目标强度；不把clip频率/漂移认定为故障根因。Objective字节完全相同，runtime重新导出原v18 SemanticRuntime，driver只改变实验/来源元数据；CPU预检已实际核对，后续GPU仍要求完整参数/optimizer/RNG/下一步loss和native重复动作恢复。

同原生video/action FM、相机/时间位置、归一化、重规划和RNG。原action DiT基础151M冻结，video/action LoRA与8小残差reader训练，H17动作实际使用的表示可更新；不是从头训练新头，不称完整AGRA/S-VAM复现。当前两相机Theia patch仅监督loss，绝不作actor输入；future tokens仍来自Gaussian。全局clip1包含原参数和仅用于loss的P，此系统差异继续保留，不顺便改clip或LR。

同训练sequence/增强像素、308训练EP、1987窗口与5k重复访问；原71独立val中固定10EP/20窗口测量。只有一个新seed、已暴露开发case与已知增强家族；开发起点与后训练示范物理状态不重合尚未核实。C0发布预训练见过libero_all，后训练只用LIBERO-10。不会从本次开发结果声称未见家族、完整LIBERO-Plus或普遍显著性。


500步CPU实际记录：新旧Theia目标相同且未加权loss约0.725/0.723；弱权重clip足迹接近Memory，但clean/光学/背景变化有取舍。只反映同一目标强度变化，不能将clip与语义作用分别作因果归因。代码、结构和固定5000终点均未更改；尚无新闭环成绩。


1000步三组同308训练EP/999窗口、同20验证窗口：弱/强Theia项0.60173/0.59863，raw拟合仍接近，联合norm>1足迹不同；clean/光学/背景存在小取舍。只有目标强度改变，不能把norm变化独立当作因果修复；仍无新增控制收益证据。


2000步实际三组都覆盖308EP/1987窗口，弱/强Theia未加权目标约0.505/0.502，联合梯度足迹与clean/光学/背景取舍不同。这只支持目标强度改变，不支持控制收益或原方法完整复现；固定5000与40开发清单保持。


2500中点真实记录补充：原core不生成额外仪器JSON，val/locked checkpoint和后续更新实际存在，纯CPU人工claim完成，不属模型/归一化/位置协议修复；额外实测RNG/模式证明标unavailable。当前目标强度变化仍有clean/背景取舍，不是控制收益。

独立接口补测：fixed_C0_target_probe仅临时解除112个自定义video LoRA包装，参考保留当前RGB＋同seed未来Gaussian，返回C0 H17；23输入/两个状态、梯度/异常/RNG均实际通过。不是PEFT API、不是新方法训练，不取真实未来，不称S-VAM/AGRA完整复现。未改变本轮Theia权重比较。详见C0_probe_completed_findings.md。

闭环完成结论：低Theia权重恢复clean离线拟合却没有OOD收益；不把P学习、grad norm或特征变化作为控制因果证据。下一已选fixed-C0 memory目标（尚未训练）只改教师函数的时变/固定来源，主对照为同336张量的v16 Memory；不是与340张量Theia直接归因单loss。原v19检查点/结果/来源不改。
