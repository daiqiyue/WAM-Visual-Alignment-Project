# 完整5000步：训练、验证和真实GPU费用

两组均经最终CPU审核，独立从共同v18410k及完整AdamW开始，固定新增5000更新；不是新action head从头训练。共同初始化已有clean腕部定位监督，发布基座见过libero_all。
图保留全部10000条原始更新及全部10个实际验证点，100点均值仅辅助展示。训练仅clean LIBERO10，固定15000终点不按曲线选择。

| 设置 | 新更新 | 动作FM | 连续动作MAE | 当前K/V KL |
|---|---:|---:|---:|---:|
| reference_and_KV | 0 | 0.00303951125 | 0.012050627 | 2.39339147 |
| reference_and_KV | 16 | 0.00304834072 | 0.0120368632 | 2.39317589 |
| reference_and_KV | 1000 | 0.00308927119 | 0.0120720281 | 2.38426539 |
| reference_and_KV | 2500 | 0.00311324193 | 0.0121718598 | 2.37579638 |
| reference_and_KV | 5000 | 0.00313136034 | 0.0122019262 | 2.36386061 |
| reference_control | 0 | 0.00303951125 | 0.012050627 | 2.39339147 |
| reference_control | 16 | 0.00305225341 | 0.0120366463 | 2.3932934 |
| reference_control | 1000 | 0.00306552156 | 0.0120388301 | 2.39358051 |
| reference_control | 2500 | 0.00307049072 | 0.0120542511 | 2.39258821 |
| reference_control | 5000 | 0.003073196 | 0.0120620907 | 2.39288604 |

动作验证142窗口/71独立episodes，K/V其中20窗口/10episodes；MAE只计归一化连续六维，不是gripper误差或成功率。验证video/reference损失没有测量，保持unavailable。

实际覆盖：`{"reference_control": {"retained_updates": 5000, "distinct_episodes": 308, "distinct_RGB_windows": 4880, "trajectory_thirds": {"2": 1649, "0": 1685, "1": 1666}, "task_updates": {"0": 500, "1": 500, "2": 500, "3": 500, "4": 500, "5": 500, "6": 500, "7": 500, "8": 500, "9": 500}, "validation_episodes_used": 0, "actual_video_FM_updates": 4834, "actual_KV_supervised_updates": 0}, "reference_and_KV": {"retained_updates": 5000, "distinct_episodes": 308, "distinct_RGB_windows": 4880, "trajectory_thirds": {"2": 1649, "0": 1685, "1": 1666}, "task_updates": {"0": 500, "1": 500, "2": 500, "3": 500, "4": 500, "5": 500, "6": 500, "7": 500, "8": 500, "9": 500}, "validation_episodes_used": 0, "actual_video_FM_updates": 4834, "actual_KV_supervised_updates": 5000}}`。4880个RGB窗与此前阶段重复；不同噪声不是新示范或新图像覆盖。

终点配对差及描述性episode区间：`{"action_fm": {"aligned_minus_control": 5.8164342936180844e-05, "episodes": 71, "windows": 142, "descriptive_episode_bootstrap_95": [1.688221971203924e-05, 0.00010672885389692349]}, "mae": {"aligned_minus_control": 0.00013983542174882447, "episodes": 71, "windows": 142, "descriptive_episode_bootstrap_95": [6.808640424816916e-05, 0.00021108002734174166]}, "auxiliary": {"aligned_minus_control": -0.029025429487228395, "episodes": 10, "windows": 20, "descriptive_episode_bootstrap_95": [-0.032387293428182605, -0.02542220801115036]}}`。一个训练seed，不能当多seed显著性检验。

本轮资格+两组主训练全部5个实际GPU allocation合计 **18091秒 / 5.025278 GPU小时**。包含加载、验证、保存、丢弃探针，不含排队、复用对照、之前reference primitive、开发评测和独立旧完整头codec验收。

辅助验证进展、动作误差和闭环收益分别解释。当前报告不包含新成功率，不因曲线下降自动追加训练；继续已锁20 clean+120旧Plus开发案例/组。
关系loss存在去均值/正尺度/通道基底的不辨识性，独立CPU数值说明在loss_invariance/。该合成性质不是实际OOD失败的因果证明，动作和参考目标也提供间接约束。
