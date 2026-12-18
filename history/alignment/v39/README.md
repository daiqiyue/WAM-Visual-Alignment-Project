# 最新：20k固定80条评测与配对统计全部完成

P无对齐clean0/10、Theia2/10；两组光照/背景/传感器均0/10，OOD均0/30。Theia仅clean任务6、7新增成功，未观察到OOD净收益。弱基础能力和全零地板效应不能作为等效或无未来信息的证明。全部真实520-step失败保留。评测分配6.608611GPU小时；严格初始化、RNG和80条来源核验通过，CPU7097817完成五模型配对统计。

原先根据clean曲线准入的v46两组50k继续，未依本次OOD调参或重新选checkpoint。CPU7098883只提取全部十任务既有clean录像固定帧；实际图像审阅仍pending。[完整完成报告](completed20k_review.md) · [80条原始视频与结果](continuation_results/rollouts.csv) · [五模型对照](../paired_head_comparison_20261115/findings.md)。

---

# 两组5k已完成并核验，原配置续训20k已提交

相同142验证窗：无对齐FM0.228832，Theia0.222127（−2.93%）；46/71 episodes较低，aux cosine loss0.604336。后半段验证仍改善，未证明平台或OOD收益。已实际查看曲线并决定保持配置继续。

独立CPU预检7085111已COMPLETED0:0，核对106个锁定源码/证据及40个案例；两组恢复资格7085112/7085120已RUNNING，后续10k/15k/20k依赖资格及逐段CPU核验。实际闭环仍not run，不能把排队算完成。

[本轮决定与进度](continuation_findings.md) · [5k曲线](review5000_results/curves.png) · [续训方案](continuation_training_plan.json)

以下保留历史阶段快照。

---

# Action-visible semantic bottleneck

当前Cosmos改编的辅助投影器只服务监督，动作读取原视频hidden states；实测对齐梯度确实进入视频LoRA，这不是断梯度错误。另一条小残差读取已无额外控制收益。v39检验更强的动作读取约束，不能预先认定其有效。

视频八层特征全部先经过共享P（2048→768），再输入原多层动作桥接器和原生DiT-B。Theia在H8监督P的输出；同结构控制也有同一P，只不加该监督。P随动作目标训练并保留部署，冻结Theia编码器部署移除。真实未来不进入P或动作输入，仍仅用于标签与视频损失。

两组从相同C0视频、相同新随机actor/projector开始。teacher/layer/学习率与原H8路线对应，结构变化单列；与v37/v38的比较只能描述系统变化，loss效应由v39匹配控制判断。

先独立smoke16→smallfit512→CPU全状态核验；通过后才从C0新起5k，不继承资格更新。课程共享总量400GB，权重/资产共享、代码日志personal；没有累计GPU小时预算。

[实际状态](STATUS.md) · [冻结方案](experiment_plan.json)
