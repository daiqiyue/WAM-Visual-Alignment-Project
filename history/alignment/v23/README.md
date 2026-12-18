# v23 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

当前v23已完整完成：clean9/10、OOD18/30，弱于均匀Memory10/10、23/30及无对齐增强9/10、24/30。40新增rollout、142验证、只读梯度和全部40抽帧AI审阅均终审，当前配置不延长或扩seed。项目目标仍active；下一步检查动作输出一致性接口。入口：[完整负结果](/path/to/Conv_AI/alignment/v23/completed_findings.md)、[STATUS](/path/to/Conv_AI/STATUS.md)。以下保留历史快照，旧pending／running不是当前状态。

实际进度：smoke407秒及CPU终审15秒已通过；独立C0固定5000作业6928491运行，成功率为空。闭环和142验证接口已CPU资格通过，真实训练终审后再派发。当前权威入口current_state.json；full_jobs.json为提交时快照。

# v23：仅检查当前／未来权重的归一化范围

v22真实完成且结果负向：clean10/10、OOD20/30，均匀Memory为10/10、23/30，无对齐背景增强为9/10、24/30。40新rollout和80旧参考均通过严格起点检查；全40三模型固定抽帧已实际AI查看。原证据只读保留在alignment/v22/completed_findings.md。当前配置不加步数、不扩seed。

实际训练记录显示v22最后500步的future名义乘数质量约21.67%，均匀方法为50%。v23只检查这一全局归一化的影响，不预先把它称作退步原因或代码故障。不是更换教师或重新实现原三篇论文。

八份实际action memory均为1×784×2048。两latent时间各392token，每个时间14×28网格，external/wrist分别左右14列。当前对应RGB0，future latent聚合RGB2/4/6/8；没有四个独立RGB未来时间token。v23在每个latent时间内分别计算平均梯度RMS、clip相对值到[0.1,10]、再归一化均值1；某个时间的全部RMS为零时该时间回退均匀权重。最终绝对上下界可能改变，不能声称最终权重都在[0.1,10]。

名义current/future质量因此各50%，各时间内仍按动作梯度保留空间／相机差别。这是乘数之和，不是实际loss或梯度分摊。权重停止梯度；原teacher-energy相对MSE不改，移动clean目标停止梯度。教师、标量lambda0.1、LR1e-5、AdamW、clip1、batch1、数据顺序、video/action LoRA与八个readers不改。原native动作expert151.9M基座保持冻结，合计336张量更新；不是从零动作头。

真实future RGB只进原视频FM；真实动作只进原FM监督和训练时的停止梯度重要性估计。当前RGB＋future Gaussian、噪声／位置／时间精度、动作归一化、4步采样、8动作和重规划不改。新增推理教师／head／projector成本为零，训练保留一次动作VJP。

先实际运行两个独立C0的16步阶段。global_parity必须精确恢复v22加权16的336参数、整个optimizer、逐步loss／权重和原生动作；之后再独立C0运行time-balanced16，检查梯度、权重、无泄漏、RNG和完整保存恢复。CPU终审及实际审阅前不提交5,000更新。

若正确性通过，固定5,000更新，独立从相同C0开始，同308训练episodes／1987窗口、同5000窗口顺序；71验证episodes不加入训练。保留0/500/1000/2000/2500/3500/5000原20窗口验证和多个锁定checkpoint，主结果只用预定5,000，不用开发成绩选早期点。

后续新闭环最多40固定已暴露开发案例，复用v21两个控制和v22负向模型的旧结果。执行接口须独立冻结／CPU资格检查，首个动作前两相机／proprio／指令／物理起点canonical检查；重置counter、缓存和RNG。真实520失败保留，基础设施错误另列。不能用v3final或140预留集调参。

新方法相对v21无对齐和均匀Memory，分别至少净增2个OOD成功、至少两个净正任务且clean不退步，才有扩seed复核优先。门槛只做开发筛选，不是显著性、目标完成或普遍鲁棒性证明。v22加权比较是归一化诊断，不能只战胜较弱v22就宣称alignment获益。

状态与真实作业见smoke_jobs.json、current_state.json。排队不算完成，未运行的成功率为空。GPU软小时限制取消，仍遵守当前ece／coe-ice／coe-gpu硬限制；每项任务单H100，独立评测可并行。代码与小日志personal，checkpoint／asset共享盘；不删除旧结果或更改其他用户作业。
