# 真实Cosmos固定参考验收：已完成

GPU7286476实际COMPLETED0:0/398秒；H100、ece/ice-gpu/coc-ice。使用已有四个checkpoint、固定20个clean验证窗口（10个episode），没有新训练、评分rollout或Shared模型写入。

- 80/80普通动作FM逐窗精确复现旧CSV。
- 80/80参考输出逐元素等于共同v18410k；切换student权重后，参考没有跟着改变。
- student的训练参数对象/指纹、注册buffer、冻结base参数以及恢复的optimizer状态保持不变。
- Python/NumPy/Torch/CUDA全局RNG保持；两个未来RGB毒化检查通过。

这是真实NoGrad/eval参考映射验收，不是训练梯度、完整AdamW下一更新、teacher移除推理或新策略闭环验收。那些仍未运行。

必须保留的报告纠错：原始summary硬编码velocity_shape=[4,8,7]不正确。真实执行guard使用(4,*item.actions.shape)，固定loader明确返回8×8 padded动作，因此该已执行协议为[4,8,8]，最后一维mask0；环境执行7维。独立验收明确拒用错误的硬编码字段，原始source和raw JSON保留。这里的8维协议由实际通过的动态guard与固定loader推导，不冒称raw直接打印的shape。

原始velocity MSE/MAE是全部8输出维度和所有时刻的函数差异，含padding，不是有效动作误差；本次未测mask后差异，保持unavailable，不能据此选训练配置或宣称动作/控制改善。后续蒸馏loss必须先按原action_mask选有效坐标再作差，不能把padding变成监督。

首次新脚本7286422因静态审查发现batch1断言错误而主动取消，203分配GPU秒、0测量；修正保持原4个diffusion draws，不改原模型/数据/动作协议。成功398秒加取消203秒=**601 GPU秒**，约0.16694GPU小时，与此前0.01完整训练/140评测费用分开记账。

实测reference NoGrad前向中位数0.1905秒/窗口，峰值allocated显存20.58GiB。这包括本验收的运行状态，不能直接当作新训练整体开销；没有新增在线推理教师或闭环延迟测量。

下一步可实现“共同初始化行为约束下的K/V对齐”及同结构仅行为约束对照，先做masked loss/零权重原生前缀/真实梯度与16更新保存恢复资格，再准入5k。当前没有新方法训练结果，也没有新OOD成绩；目标仍未达成。

[独立核验主记录](GPU_7286476/independently_verified.json) · [原始记录（含已注明错误字段）](GPU_7286476/completed.json) · [实际源码快照](GPU_7286476/source_at_execution.py) · [实际Slurm费用](GPU_7286476/sacct_verified.txt) · [首次脚本错误与取消](attempt_7286422/cancellation_reason.json)。
