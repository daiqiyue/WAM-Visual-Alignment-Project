# Theia H8读出：时间/相机拆分

只读预先固定的500/5000 checkpoint，相同71 episodes/142窗口、相同900+i噪声和原视频动作条件前向。0训练更新/0rollout。所有点保留，拆分均值精确复现已有总cosine loss（容差1e-6）。

| 步数 | 相机 | 时间 | cosine | MSE |
|---|---|---|---|---|
| 500 | external | current | 0.274012 | 0.544528 |
| 500 | external | future | 0.159776 | 0.572312 |
| 500 | wrist | current | 0.284318 | 0.515915 |
| 500 | wrist | future | 0.139032 | 0.532711 |
| 5000 | external | current | 0.603978 | 0.227795 |
| 5000 | external | future | 0.571018 | 0.238624 |
| 5000 | wrist | current | 0.581807 | 0.206022 |
| 5000 | wrist | future | 0.550032 | 0.211423 |

真实未来只用于事后计算指标，没有进入视频或动作输入。重复当前教师与重复学生当前读出的参照分别保存，不能混称同一个基线；各指标均不代表闭环控制收益。

[全部逐窗/视角/时间](readout_splits/per_window_view_time.csv) · [重复当前参照](readout_splits/repeat_current_references.csv) · [端点和一致性证据](readout_splits/result.json)
