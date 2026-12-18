# 只读接口排错已完成（UTC 2026-11-18T04:00:19.834343+00:00）

0新增训练更新，0新增完整rollout。两个GPU检查7152101/7152105实际COMPLETED；最初新增审计辅助函数解包错误7151868 FAILED及CPU最小复现/独立修正版保留，未影响旧实验。总分配0.3783 GPU小时包含失败成本。

关键证据：同一无对齐20k checkpoint、同20固定验证窗、视频和动作头权重不变，learned32 memory动作FM0.057978；直接恢复原生784后0.003233（约17.9倍），原生池化32仍0.058964。这是离线诊断，恢复原生接口后的闭环成功率未运行，不能声称clean已修复。

训练/推理context、native显式采样、移除监督头并冻结后的动作完全一致。4模型×10规范起点的40段旧首段动作精确重放，执行首8步动作逐元素误差0；20窗FM与历史逐点误差0。所有应训练的参数都真实更新/optimizer step20000、FP32且finite。原action head只训练Q/V LoRA475136参数，并未全量重训；旧warm baseline也用LoRA。

旧密集路径保留原生current/future784token+初始恒等多层残差；新路径三层current槽→13.79M预测器+1.05M投影→32token，丢弃直接dense旁路。上游仍有future-noise slots，不能说模型没有未来位置。memory幅度和跨token空间变化都明显改变；新模块LR和路由也不同，无法单独把退化归因于token数或LoRA。

当前决定：不加步数、不自动全量重训head或开展OOD评测。先把原生接口兼容性和clean回归作为下一阶段准入条件。本轮已回答工程路径和接口退化证据；未回答恢复dense后的真实闭环成功率。

[详细报告](findings.md) · [实际数值与恢复证据](audit_result.json) · [同权重memory对照](native_memory_comparison.csv) · [142窗配对](paired142_validation.csv) · [实际作业成本](gpu_accounting.json) · [诊断图](/path/to/shared/assets/cosmos_visual_alignment/v68_interface_audit/figures/interface_audit.png)

---

以下保留执行前历史状态：

# 32-token接口只读排错

running：CPU检查已有checkpoint和optimizer；GPU7151868已提交，用固定20验证窗和10个clean初始观察比较旧warm baseline与v67三组。0优化器更新、0新增闭环rollout，不加步数。

completed：旧基线和三新分支20个clean案例初始物理状态、RGB、proprio与instruction全部相同。旧clean20/20；新5/20、12/20、10/20；新失败全部520步上限。旧142窗动作FM0.00429343，新0.06350793/0.06054050/0.06181370，约14–15倍。

重点：旧接口784个current/future token和多层残差，初始保留C0；新接口仅直接取current槽的H8/H17/H27，压缩32状态，完全替换dense memory；原生action head只更新rank8 Q/V LoRA，并非全量重训。属于明确结构差别，尚未证明是唯一根因。

[预锁诊断计划](diagnostic_plan.json) · [已有结果独立核对](existing_records.json) · [作业](jobs.json)。旧代码与结果只读保留。

Shared本次完整成功扫描（UTC 2026-11-18T04:04:29.544603+00:00）382,499,271,680B = 382.499GB / 400GB。比上次仅新增约5.1MB，没有新增模型checkpoint。[测量](storage_verified.json)。
