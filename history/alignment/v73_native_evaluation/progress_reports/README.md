# 实际主训练曲线

最新图：[/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T091358175107Z/main_losses.png](/path/to/shared/assets/cosmos_visual_alignment/v73_native_evaluation/progress/20261118T091358175107Z/main_losses.png)。原始逐点CSV、源日志完整前缀SHA、图表脚本SHA与snapshot.json在同一Shared目录。

CPU整理，0训练更新、0新增rollout。不混入16步资格；排队的current/future无主曲线，不画零值占位。验证只画真实142窗/71episode测量点，不连线/插值，y轴从0开始；训练保留每点，粗线仅为100-update窗口内有效测量均值。

2500窗口中80个video loss为null：原训练在未来帧无效时只跳过video loss，不跳过动作更新。CSV保留null，不能画作0。本绘图工具初版因此TypeError，失败和源SHA保存在plot_failures.jsonl；仅修复CPU绘图，不修改训练/策略源码，不重启GPU。

图已由AI实际查看，不声称人类审阅。早期loss基本持平，不能推出控制收益或充分收敛。新成功率保持unavailable。
