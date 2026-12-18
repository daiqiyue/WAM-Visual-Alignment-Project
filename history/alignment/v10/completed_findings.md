# v10 complete: native-memory Theia alignment did not add OOD gains

单seed、各2000次动作更新、固定40个旧开发案例。新H17完成40/40；复用旧无对齐/H8各40条，共80条参考。不是完整LIBERO-Plus或新正式测试。

|配置|Clean|OOD|光照|背景|传感器|
|---|---:|---:|---:|---:|---:|
|无对齐基线|100% (10/10)|50% (15/30)|80% (8/10)|40% (4/10)|30% (3/10)|
|Theia-H8|90% (9/10)|53.3% (16/30)|80% (8/10)|40% (4/10)|40% (4/10)|
|Theia-H17|100% (10/10)|53.3% (16/30)|80% (8/10)|40% (4/10)|40% (4/10)|

![Actual success rates](evaluation/figures/success_rate_matched2000.png)

## 结果实际回答了什么

H17相比H8只恢复clean_case009（mug放入微波炉并关闭）；30条OOD成功标签全部相同。H17相比无对齐只新增plus_case005（task1，Sensor Noise noise_30）成功，没有其他成功翻转。这与旧H8的同一个传感器收益一致，不是两份独立收益。背景仍失败6/10，传感器仍失败6/10。
全部40个案例的首chunk动作在两种参考比较中都发生变化，teacher梯度也确实能更新动作读取的视频表示。因此本次没有增量OOD控制收益，不能解释成表示完全没接入；也不能把动作变化或对齐loss降低当作鲁棒性提升。
H17 OOD53.3%比自身clean100%低46.7个百分点，目标远未达到。一个seed、每任务每类别一个暴露案例不足以宣称普遍显著性，不启动新正式三seed或使用预留140例挑选配置。发布C0见过libero_all，我们的后训练仅LIBERO-10。

## 学习与正确性

H17验证对齐1-cos在0/1000/2000为0.993483/0.626078/0.523411，终点比H8低3.91%；动作FM为0.00189449/0.00186357/0.00194460，中期改善未保持。终点动作loss比无对齐高0.37%，比H8低0.33%，不是稳定验证优势。三点不足以证明平台；继续拟合目标也没有构成继续同配方训练的控制依据。
数据覆盖308episodes、1987windows、1940次有效video FM；全部2000采样顺序与两对照相同。H8重放16、H17完整前缀、原生动作初始化、真实video-LoRA教师梯度、未来mask、无GT future进入动作、精确参数/全部loss恢复和推理重复检查通过。没有改动作归一化、时间精度、位置编码或未来noise槽。
93个评测源文件保持原样；40条counter/cache/RNG/动作检查以及80对起始物理状态和输入精确匹配。14个失败均为真实520-step-limit，无基础设施错误或为改善成绩重跑。随后状态允许自然分歧。没有人类语义失败标注。

## 资源与可复查入口

实际分配GPU时间602+2588+1695=4885秒，即1.3569 H100 GPU-hours，含加载、暂存和CPU仿真等待，非纯计算。旧v8/v9及其他阶段费用另计，未清零。CPU终审48秒、最终图17秒另计。在线不运行Theia教师，辅助projector在加载后移除；本轮驻留policy每8动作chunk中位数0.26057秒，排除renderer/IPC/模型加载，含首prompt编码。顺序计时的小差异不能归因于teacher层或训练loss的在线开销。
权重：outputs/H17_full2000_attempt0/warm_theia/seed0/step_02000_locked.pt（团队共享别名）；SHA256 ab818463a92a7585f4726768990b87fba38f89cb7cd70fd88c00fd3a166bb980。逐案例CSV：evaluation/closedloop_by_case.csv；全部配对：closedloop_paired_cases.csv；所有实际录像：evaluation/control_gallery.html；完整曲线：evaluation/learning_progress.md。证据与存储scope：evidence/completion_review.json。

## 下一项唯一决定

不延长当前clean-only Theia-H17，不重跑v3 final，也不把1k权重改为本轮选中模型。下一项保持Theia/H17/动作结构/冻结范围/学习率/对齐权重，使用现有v8光度增强及其已完成匹配控制，测试以冻结clean教师目标监督augmented-student表示。动作仍实际读取该H17；真实未来teacher只进loss。新方法独立从C0开始，不继承v10训练权重；先复现旧增强控制前缀，再通过梯度/泄漏/恢复和成本smoke。
这是针对“clean目标可拟合，但共同背景/传感器失败仍在”的可检验假设，不是已证实根因或保证正收益。若比较v10 clean-only与新增强方法，须如实注明训练分布/动作目标差异；主匹配参考为v8同增强无对齐及self-consistency，不把v7基线冒充同增强控制。
独立数据核查还发现官方raw HDF5有47D sim states及模型XML候选来源，但尚无LeRobot episode/frame join或clean重放，不把它称作已实现的真实同状态重渲染。当前下一项可以复用现有增强，不被该后续数据工程阻塞。
