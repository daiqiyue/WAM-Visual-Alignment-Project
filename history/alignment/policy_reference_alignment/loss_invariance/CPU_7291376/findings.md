# 当前K/V关系loss的可辨识范围：CPU数值检查

使用当前真实损失函数，输入为固定合成CPU张量；不是实际策略干预、不是OOD失败根因证明。
保留两相机当前392和未来392个位置，只改变当前；全部未来K/V逐值不变。

| 条件 | 关系KL | KL变化绝对值 | 普通attention输出RMS变化 |
|---|---:|---:|---:|
| unchanged | 6.6979828 | 0 | 0 |
| current_per_view_key_offset | 6.6979828 | 0 | 0.0262873 |
| current_per_view_value_offset | 6.6979828 | 0 | 0.404552 |
| current_per_view_both_offsets | 6.6979828 | 0 | 0.496424 |
| positive_current_key_value_scales | 6.6979828 | 0 | 0.0540534 |
| independent_current_key_value_rotations | 6.6979828 | 0 | 0.0596805 |

损失按每个视角减去patch均值、归一化并比较关系矩阵，因此不能直接约束该视角当前的共同均值、正尺度和通道基底。
普通attention在相同变化下可以改变。当前主动作loss及固定参考可对这些方向间接施加约束；共享参数也可能间接改变均值。
这只限定“验证alignment loss更低”能够支持的解释，不代表真实策略已出现这些变换或它们解释了背景失败。
当前两组固定训练和开发评测保持不变。后续若验证绝对表示的新方案，应保留对应对照并实际测试控制，不能将本CPU检查算作成功率收益。
