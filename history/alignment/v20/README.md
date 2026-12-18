# v20 当前状态 · 已退出研究主线

2026-11-11 按用户要求撤下针对评测扰动设计的训练路线。本版本相关策略权重已删除。v14 的光度增强对照权重作为历史参考保留。v28 和 v31 原为只读诊断，无新增策略权重。历史结果、日志、录像和冻结源码快照保留用于审计。

[清理范围与实际执行记录](/path/to/Conv_AI/alignment/cleanup_20261111/README.md) · [当前视觉编码器对齐入口](/path/to/Conv_AI/alignment/VISUAL_ENCODER_ALIGNMENT.md)

以下保留旧状态快照。

---

当前状态（2026-11-10T03:53:51.453266+00:00）：v20已全部完成并终审，40新＋40旧有效开发rollout、0基础设施错误。**固定C0目标：clean10/10、OOD18/30（光照9、背景4、传感器5）；匹配Memory：9/10、21/30（9、6、6）。** OOD一增四损、净−3，不满足预先seed复核门槛，不扩这条分支。

两端点142窗口/71episode验证也实际完成，原20基线313/新模型398项标量全部精确复现。新目标clean表示更近C0，但背景距离更远；这与本次结果相符，不是单一表示机制的因果证明。

最新证据：[v20完整负结果](/path/to/Conv_AI/alignment/v20/retry1/completed_findings.md)；[当前状态](/path/to/Conv_AI/STATUS.md)。下方为保留历史，旧running状态不是当前进度。

当前状态（2026-11-10T03:38:22.204429+00:00）：v20 **5,000步训练已实际完成并恢复终审通过**，GPU6911229/10,120秒、CPU6911230/90秒；336可训练张量、完整optimizer/RNG、loss/增广、原生动作重复检查通过。完整曲线CPU6911393/22秒完成，2图实际AI查看、人类0。

目前**五个H100 GPU作业实际RUNNING**：四组固定40闭环开发案例6914966/67/68/69，以及新模型142窗口验证6914975。原40旧Memory案例复用。新结果尚未整体验证，成功率保持空；CPU主报告6914970、全部40配对录像6914974与预先priority6914973仍等待。

最新证据：[5,000完整训练报告](/path/to/Conv_AI/alignment/v20/retry1/training5000_findings.md)；[当前状态](/path/to/Conv_AI/STATUS.md)。下方历史记录中的旧running状态以当前入口为准。

当前状态（2026-11-10T03:16:36.051881+00:00）：v20 同一训练GPU6911229实际RUNNING，已读到 **4539/5,000** 次更新。旧Moving-Memory固定5,000端点的扩展验证已实际完成：**GPU6914248/541秒、CPU6914249/26秒**，71episode/142窗口，原20窗口313项标量精确复现，336可训练张量及RNG/模式/hook检查通过。

原20与扩展142的clean动作loss分别为0.02452222/0.05014764，光学为0.04359698/0.08378509；背景/视频均值反而较低，说明样本集合不同，不能称作模型时间退化。原20曲线与142端点统计分开。新Fixed-C0端点尚未验证：CPU6914298等待实际5,000恢复CPU6911230后提交；142配对CPU汇总由6914481继续调度。原40新闭环案例尚未运行，新成功率保持空。

最新证据：[基线142补测](/path/to/Conv_AI/alignment/v20/retry1/diagnostics/validation71/baseline142_completed_findings.md)；[当前状态](/path/to/Conv_AI/STATUS.md)。以下为保留历史记录，旧状态以当前为准。

v20固定C0目标已完成真实smoke并终审（GPU6911227/940秒、CPU6911228/26秒）：原Memory16步336参数/完整optimizer/动作精确等值；新目标16步恢复、C0稳定性、原生采样与4窗口32次诊断后恢复均通过。完整5000 GPU6911229已独立C0实际RUNNING，未继承smoke；40开发未运行，新成功率空。首CUDA失败326秒保留，已完成GPU共1266秒，训练成本未定。入口[smoke报告](retry1/smoke_completed_findings.md)、[当前状态](continuation.json)。旧Theia17/30无收益、v3final不重跑、140预留不运行、目标未达；下方旧进度历史。

原方案/记录（历史）：

# v20：固定C0目标对照，正在实现

v19已经完整完成，低权重Theia clean10/10、OOD17/30，相对Memory21/30没有OOD新增成功而损失4例。结果与所有旧文件保留。依照新成绩前冻结的规则，本轮选一个固定C0参考目标对照，不继续扫Theia或扩弱分支seed。

student.py复用原Memory的完全相同WarmRuntime构造与初始化审计，训练仍只用v16 NativeWindows。参数张量336，原动作expert/多层reader、LoRA、LR/clip/权重/原FM/数据/随机规则不变。objective.py把训练Memory目标换成冻结C0 H17；reference-off直接调用原update/validate。额外固定参考验证列与原own-clean误差分开，不能混称同一MSE。

C0参考函数来自已完成的v19独立接口检查：46次精确比较、RNG/模式/异常恢复及活跃图梯度通过；这尚不能替代本方法自己的真实优化与恢复测试。C0 eval和student train的初始目标是否逐元素相同需测量，不预设。共同actor初始化及FM/视频/增强原语仍须相同。

目前只有CPU语法/结构检查，driver与完整来源尚未冻结，没有GPU作业、新checkpoint或rollout。下一步补齐固定契约，CPU实读原数据后，先16步旧Memory等值及16步新目标真实恢复；通过后才独立同C0固定5000及原40开发案例。旧结果不覆盖、v3final不重跑、140预留不运行、不自动延长预算。
