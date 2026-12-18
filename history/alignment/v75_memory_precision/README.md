# 只读多层memory精度与使用检查

入口plan.json，实际GPU7157446，新增获准ece/coc-ice/coc-gpu L40S池。它不迁移或修改H200主训练，不是H100闭环结果；四个固定旧clean训练窗口、C0+三个2500模型状态，0训练更新、0scoredrollout。

源桥实际计算base(H17)+adapter(LayerNorm/MLP(hidden_layer)).to(base.dtype)，8个输入源层[0,4,8,12,15,19,23,27]、两native时间槽/两相机。捕获真正post-MLP、cast后的残差，逐元素核对实际memory加法，记录raw median/RMS、residual RMS、BF16与FP32参考变化数及吞掉的非零变化。FP32参考只用于统计，不输入actor；不放大残差、不修改normalization/precision。

重复native的同状态/同seed物理动作必须精确相等，验证observer不消耗随机数。base_only仅移除所有额外多层残差，保留H17的784个当前+未来noise位置；不叫去掉future。记录动作变化不等于控制净收益。不能因RMS小断无用，也不能因FP32有差异认定BF16是故障根因。仅存scalar统计与小动作数组，不缓存全数据hidden states。

L40S首先过完整C0/native parity和严格checkpoint恢复才能报告兼容；未运行或失败保持真实状态，不能代替完整训练、H100部署或LIBEROPlus评测。科学source、旧checkpoint和v3/v4正式结果保留。
