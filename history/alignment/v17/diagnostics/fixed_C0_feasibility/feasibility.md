# 固定 C0 参照：仅 CPU 源码可行性核对，未选择／运行新方法

现有 v17 四个训练、5000 终点和160条开发评测均不改。没有新 GPU 作业、训练或 rollout。仍先等三 seed 的闭环结果；本文件不是已实施的下一轮。

已有表示诊断发现，自身移动 clean 目标的相对改善大于固定 C0 参照下的改善，且 clean 表示漂移较大；固定 C0 下仍有改善，不能称为只有目标移动，更不能当成 clean 失败的已证实原因。C0 也可能阻止有益适应，未必是更优教师。

代码可行性：`src.runtime.LoRALinear` 冻结原 `base`，另有 FP32 的 A/B 和 `scale=1`；视频原基座没有被优化。一个将来可能的参照可以暂时关闭视频 LoRA、取 clean 当前观察加相同未来噪声的 H17，重复给八个 reader 作为不更新的目标，同时跳过学生的 residual bridge。`v3/benchmark_runtime.py` 曾对零视频 LoRA 与拆除 wrapper 的原生动作做同设备等值检查；它没有证明本轮已训练 LoRA 下临时关闭路径、完整 teacher/student 梯度和恢复正确。

如果将来采用，只改变参照来自固定原 C0 而非移动学生，保留学生动作 FM、原视频 FM、增强、LR、LoRA、八个实际 actor memories、0.1 权重与固定预算；这属于目标参照的独立消融，不称为 S-VAM 或 Theia。教师不使用真实未来 RGB／状态／动作，不在线运行。即使 reference 里包含未来位置，它们也是同噪声条件下的 C0 隐藏表示，不是完整生成未来视频的语义／几何目标。

待实际验证的门槛：同一当前图像和噪声下与全新 C0 H17 的等值；临时 scale/模块模式/缓存/RNG 恢复；教师完全无梯度；对齐梯度进入学生实际读取的表示；学生 checkpoint 恢复、原生动作采样和无未来泄漏。teacher 前向应发生在学生 autograd 图构建前，防止 checkpoint 重算时状态被临时切换。未完成这些门槛不能宣称可运行。

另一个已核实的限制：trainable LoRA 是 FP32，不能把 frozen native BF16 或 memory BF16 混称为“LoRA 优化器全部 BF16 导致训练停滞”。各当前模型已有参数审计的真实 dtype 计数见 source_contract.json；该审计发生在 warm bridge 构造前，不能把它当成 bridge 的独立 dtype 测量。本轮没有改精度、gate、归一化或融合结构。

决定仍是完成现有三 seed 的闭环复核。此候选没有入队，不启动新的权重／教师组合扫描，也不打开140保留评测。
