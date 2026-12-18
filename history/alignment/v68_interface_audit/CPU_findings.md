# 已完成CPU排错，GPU只读核验中

已经核实：20个clean案例的起点、RGB/proprio完全一致；全部新增失败是真实520-step-limit。相同142验证窗全部差于warm dense基线，动作FM由0.004293变为0.06054–0.06351。最后1000个训练窗口也逐条相同，新动作loss0.0735–0.0764，旧0.00869；训练端也差，不只是评测评分。

所有动作LoRA64张量/475136参数、视频LoRA224张量、预测器65张量和memory_projection2张量都有真实更新且optimizer step20000，均FP32且finite。none的36个loss-only监督头无梯度/无更新是无对齐对照的预期，不是漏训。

旧基线用784个current/future latent token和初始恒等的多层残差；新路径用三层current槽392tokens/layer，经全新非恒等预测器变为32token，原action head基座冻结、只更新475136个Q/V LoRA参数（旧warm基线同样用action LoRA）。上游视频仍有future-noise slots；不能称没有未来位置。直接读出位置/层数、残差结构和新模块学习率也同时不同，不能把结果归因于token数量这一项。

GPU7151868完成10/10规范起点重建，但新增审计辅助函数返回值解包错误中断。最小CPU复现和修正版回归通过；原失败、原脚本及初始诊断输出保留，没有影响v67训练/评测。独立修正版7152101保持相同案例/指标；零更新memory替换7152105依赖其通过。所有检查0优化器更新、0新闭环rollout。

参数计数说明：旧warm初始化总167793160减可训练4719616，冻结native head实际163073544参数；151922176是内部DiT core的打印计数，不是完整action head。
