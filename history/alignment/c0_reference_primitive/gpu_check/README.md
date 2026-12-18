# 状态更新 2026-11-24T15:40:39.131585+00:00

真实GPU资格已完成；请先读[独立验收与已知报告纠错](findings.md)。80项参考等价/旧FM复现均通过；raw硬编码shape7不使用，训练实际padded8维协议保留。0策略更新/rollout/Shared写入。下面保留运行中的历史快照。

# 真实固定C0参考前向验收

状态(2026-11-24T15:19:12.998200+00:00)：GPU7286476实际RUNNING，H100/ice-gpu/coc-ice/ece。新脚本首请求7286422因静态核对发现错误batch1断言主动取消，203分配GPU秒，0测量/策略更新。该错误属于新验收脚本，旧模型/训练/评测不受影响。原plan/source/log全部保存在attempt_7286422，修正保持原4次训练diffusion draws，不改模型配置、20个窗口或四个checkpoint。

固定20个clean验证窗口/10episodes，四个已有权重共80项。共同10k参考只初始化一次；切到其他15k权重后仍须精确复现共同10k输出，并保留student参数/registeredbuffers/全局RNG/优化器state。原动作FM逐窗与已有CSV精确复现。此轮0优化器step、0评分rollout、0新Shared模型资产。

训练动作8维，末维padding且mask0；环境动作7维。动态核心guard使用实际item.actions.shape，保持[4,8,8]协议。当前执行源码末尾硬编码velocity_shape=[4,8,7]为已知报告元数据错误；独立验收必须注明并修正，原始结果保存。原始velocity MSE/MAE包含全部8维，是全输出函数差异，不能解释为mask有效动作误差，也不能据此选择新训练。[已知报告边界](known_reporting_caveat.json)。

真实80项与未来RGB tripwire、C0参考状态/RNG等检查尚未完成，不标passed。小网络CPU检查不能替代本次，也不替代之后新训练的17步零权重回归、16更新/梯度/完整AdamW恢复。

[固定plan](plan.json) · [实际提交](submission.json) · [首次取消与修正](attempt_7286422/correction_verified.json)。
