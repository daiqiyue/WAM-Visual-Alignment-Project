# v19：3500步真实验证与曲线

原GPU6907569通过3500更新及预定验证，继续原固定5000训练。CPU6909546实际COMPLETED39秒；10500 raw行为3500新记录＋7000旧对照，不是10500次新训练。1张图已由AI实际查看，人类审阅0。

| 同3500步设置 | Clean action FM | 官方光学action FM | 背景action FM | Video FM | Memory相对MSE | Theia未加权loss |
|---|---:|---:|---:|---:|---:|---:|
| Memory | 0.02498588 | 0.04707217 | 0.26991900 | 0.12490994 | 0.06360944 | unavailable |
| Theia 1.74 | 0.02994495 | 0.04536962 | 0.24244737 | 0.12823137 | 0.03870610 | 0.41560006 |
| Theia 0.174 | 0.02499547 | 0.04666542 | 0.26636270 | 0.12507504 | 0.06128002 | 0.42581605 |

相对匹配Memory，新权重clean +0.04%、官方光学-0.86%、背景-1.32%、video +0.13%、moving-clean memory -3.66%。这支持clean代价较小、少量扰动离线改善；差异仍小，不等同成功率收益。

相对旧高权重，新权重clean -16.53%、video -2.46%；但官方光学+2.86%、背景+9.86%、moving-clean memory +58.32%、Theia项+2.46%。较强辅助拟合与clean退化并存，不能只呈现其中一个方向。

新Theia验证项2500→3500为0.47377920→0.42581605（-10.12%）。这是该区间验证目标继续有进展，不证明已平台化、未来表示有控制净帮助或需要自动延长训练。原始点为0/500/1000/2000/2500/3500；同一20窗口/10episode，不声称全部71验证episode均被测量。

各组都已覆盖308训练episode和1987合格窗口；3500是更新/访问数。Norm>1：Memory 515/3500（14.71%），中位norm 0.29119；Theia 1.74 3308/3500（94.51%），中位norm 1.44136；Theia 0.174 522/3500（14.91%），中位norm 0.31984。clip频率不是有效学习率比例，也不是控制失败因果证明。

3500额外实测仪器文件passed/RNG_unchanged/module_modes_restored均为true。原CPUobserver6908594已完成全部四项CPU读者派发，Slurm COMPLETED2921秒；这不是训练或闭环评测完成。本次CPU6909546也已独立确认COMPLETED。2500的原core额外仪器unavailable说明继续保留，不补造。

原始验证点、训练前缀与配对CSV：monitoring/milestone3500_CPU_6909546。图表：/path/to/shared/assets/cosmos_visual_alignment/figures/v19_weight_tenth/step3500_CPU_6909546/validation_losses.png（同目录PDF）。AI审阅记录单独保留在AI_plot_review.json，不改写原始summary里的生成时pending快照。

下一步只等待同一GPU6907569完成固定5000并通过CPU6907570完整恢复终审。原CPU6907632随后才提交四个10例GPU开发评测；6907795整理完整曲线。40新增有效rollout仍为0，新成功率为空。不给当前弱配方自动加步/加seed，不运行140预留或重跑v3final。下一方法未选定；fixed_C0_target_feasibility只是CPU仅读核查。目标仍未达。
