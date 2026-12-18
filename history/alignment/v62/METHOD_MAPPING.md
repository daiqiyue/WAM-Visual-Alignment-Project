# 机制与适配边界

保留固定CLIP-L14全部权重、原processor、相同10条完整LIBERO训练指令embedding、同40个clean训练图，仅将教师最后层QK attention换为官方QQ/KK softmax相加，保留原residual与MLP。HF分离Q/K/V矩阵与官方packed矩阵的算子比较全部40图相对RMS=0，native最后block恢复误差约1.5e-7，原空间图差0。

原SCLIP语义分割还使用分类词表/prompt ensemble、可选滑窗/PAMR；本实验没有这些，且使用L14/224的现有权重。只复核核心CSA，不声称原论文全流程复现或语义分割accuracy。CPU FP32/batch1不冒充GPU BF16、B4或策略梯度验证。

未来拟对齐原动作实际读取的空间分布，保留原actor/readers/videoLoRA和point/action/video目标；当前尚未接入policy或训练，不把图更合理当闭环收益。所有目标来自clean当前RGB/原指令，没有Plus输入、扰动增强、模拟器标定、未来状态或GT物体mask。
