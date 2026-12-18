# v16光学扰动覆盖CPU检查

已用20个固定验证当前窗口、10个验证episode，对五族×四严重度完成400组真实图像比较；不是400个独立示范。原始图像和腕部不变，NumPy RNG恢复、首次窗口20种重复图像一致。无GPU、无训练、无新增rollout。

官方算子为已固定LIBERO-Plus源码中的原函数体，按先对原始相机图像加噪、再180度转为policy输入的顺序执行。旧v9本来就只对外部相机使用廉价近似；这里检查函数/强度覆盖，不是修复相机范围。

原始结果在all_actual_image_metrics.csv。固定例图展示同一验证窗口的所有五族和严重度2/5/8/10，未按效果选择图像。旧近似强度与官方严重度只按名义rank对应，未经校准，不把两者数值视作等价。

RMS、边缘统计和图像外观不证明任务可完成或alignment有效。新训练对照尚未固定或提交；先审阅本CPU证据与成本，再决定一次保持C0/数据/教师/动作头/LR/主要目标不变的最小匹配比较。

图表：/path/to/shared/assets/cosmos_visual_alignment/figures/v16_optical_coverage/fixed_attempt0。LIBERO-Plus原源码、v9代码和数据/分析来源已冻结在coverage_plan.json；旧v15/v14结果不改写。
