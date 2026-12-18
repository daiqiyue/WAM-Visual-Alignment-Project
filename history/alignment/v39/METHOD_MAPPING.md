# 最新：20k固定80条评测与配对统计全部完成

P无对齐clean0/10、Theia2/10；两组光照/背景/传感器均0/10，OOD均0/30。Theia仅clean任务6、7新增成功，未观察到OOD净收益。弱基础能力和全零地板效应不能作为等效或无未来信息的证明。全部真实520-step失败保留。评测分配6.608611GPU小时；严格初始化、RNG和80条来源核验通过，CPU7097817完成五模型配对统计。

原先根据clean曲线准入的v46两组50k继续，未依本次OOD调参或重新选checkpoint。CPU7098883只提取全部十任务既有clean录像固定帧；实际图像审阅仍pending。[完整完成报告](completed20k_review.md) · [80条原始视频与结果](continuation_results/rollouts.csv) · [五模型对照](../paired_head_comparison_20261115/findings.md)。

---

20k已完成并独立核验：同结构Theia验证动作FM低6.977%，不等于OOD收益；P推理保留、teacher loss-only。固定80开发评测已运行。clean验证仍改善，因此v46另锁50k等预算，不改变本20k合同。

15k执行更新：P仍为动作必经通道、Theia仅为loss教师，两个匹配组的恢复/原生推理已核验。相对FM低5.22%不等于鲁棒性收益。新闭环尚未完成。

# 方法对应和边界

- 共同主干：Cosmos-Predict2.5-2B/C0，Q/V rank8视频LoRA；完整随机DiT-B，八深度[0,4,8,12,15,19,23,27]逐层读取，原4步采样、8动作块。
- 新结构：所有视频memory先经过共享LN2048+Linear768，再由LN768+Linear256/四层空间桥/Linear2048读取；监督P与动作P是同一参数。
- semantic_control：上述全部结构和参数，只有原action/videoFM。
- semantic_theia：相同结构/初始化，H8输出再加冻结Theia patch cosine0.1。教师真实当前/+2仅loss，在线保留学生P。
- 这是新的Cosmos结构消融，不是AGRA或S-VAM完整复现；保留S-VAM兼容的多深度memory接口，但本轮未加入其模块。
- 时间和相机：T0当前+压缩未来[2,4,6,8]，external/wrist左右排列，784token；teacherRGB+2只是未来组代表，不能声称逐未来帧对齐。
- 不能把架构改动或新随机actor训练收益单独归因于Theia loss；不把native/action-RGB接口改变视为对齐贡献。

父训练器诊断字段`teacher_and_alignment_projector_are_not_action_inputs`是旧v6文字；其实际断言只检查alignment loss与动作head参数无依赖。在v39，P明确是动作输入，不能沿用该字段文字解释。新`action_reads_projector.json`直接验证动作loss对P的梯度为正，教师仍只服务loss；见[inherited_diagnostic_scope.json](inherited_diagnostic_scope.json)。未为此改写旧源码、参数或重跑模型。


## 5k之后的独立续训

新continue_train驱动保持原Runtime/P/teacher/LR和严格初始化合同。每组只恢复自己的5k，不串接另一组参数；额外16更新只做资格，主段从原5k重新开始。推理保留P，教师仅损失。20k后固定80开发案例，非完整/未见Plus；具体见continuation_training_plan.json与continuation_findings.md。
