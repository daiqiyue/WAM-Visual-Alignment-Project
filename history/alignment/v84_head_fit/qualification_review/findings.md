# 真实完整动作头更新：恢复正确，16步未显示拟合改善

UTC 2026-11-18T21:07:29.851091+00:00。CPU7161924、GPU7161932、独立CPU7161933均COMPLETED0:0。

## 已实际证明

learned32/reference_full独立从C0开始，完整动作头163,548,680参数，state/supervision lr1e-4与video/action lr1e-5均保留。原action FM与video FM保留；无教师、对齐loss、Plus数据、环境增强或创新量加权。

执行16次更新，原动作头主体与video LoRA参数确实改变。保存非零AdamW状态，再完全销毁/重新构建Runtime，加载第16步后重放第17步，全部638个trainable参数张量、602个AdamW参数状态、RNG和下一步action/video loss与梯度范数精确一致。602个实际moment step均16。两次验证重放不计保留步数，实际18次step调用，最后恢复16。

[真实checkpoint](/path/to/shared/assets/cosmos_visual_alignment/v84_head_fit/qualification/GPU_7161932/checkpoint_00016.pt)，2,209,109,245 bytes，SHA256 5a5aaf107aad23e4438fec929a9135b97251525cae0efe0d027298ecbc177aee。包含完整非零optimizer/RNG，可精确恢复，旧模型/结果保留。

## 尚未显示改善

| 固定离线窗口 | 更新前FM | 16次后FM | 改善/变差窗口 |
|---|---:|---:|---:|
| 训练窗口池20（其中16实际训练） | 0.320794 | 0.414210 | 5/15 |
| 已训练16窗口 | 0.283775 | 0.361978 | 5/11 |
| 尚未训练4窗口 | 0.468870 | 0.623138 | 0/4 |
| 独立验证20窗口/10episodes | 0.582542 | 0.779579 | 6/14 |

所有窗口保留；这不是挑选好看的案例。训练/验证使用固定独立noise规则与eval模式，不能将逐步随机train loss和上述固定eval FM直接混为一条曲线。

16次不足一轮20训练窗口，不能据此称平台期、训练充分或完整动作头不能学习；但也没有证据支持立即扩大为6×512步。当前不提交这些拟合，也不进行新闭环/Plus评测。恢复正确与学习效果是两个问题。

## 唯一下一步

v85固定4个零更新条件：全初始化、只换入16步动作头、只换入16步非动作模块、全16步。复用同20训练窗口池和20独立验证窗口，要求原0/16端点每个loss精确重现，再分析head/nonhead变化及非线性交互。nonhead包括video LoRA、状态预测/投影与未使用的监督头，不能仅凭该组归咎video encoder。

GPU7162129正在执行，独立CPU7162139 afterok等待；计划和代码在../v85_component_drift，不增加训练步数。换入模块会改变输入分布，离线FM干预不是闭环因果收益。没有新成功率，旧OOD结果与结论不变。

## 资源和覆盖

472GPU秒=0.1311小时，含加载/验证/恢复；非纯训练耗时。实际16训练windows/16episodes，10任务；离线池20训练episodes与10独立validation episodes。此前308/71是可用全量split，不冒称本次训练全覆盖。发布C0先前见过libero_all。

[逐窗口配对](paired_offline_windows.csv) · [独立CPU核验](/path/to/shared/assets/cosmos_visual_alignment/v84_head_fit/qualification/GPU_7161932/CPU_verified.json) · [实际GPU结果](/path/to/shared/assets/cosmos_visual_alignment/v84_head_fit/qualification/GPU_7161932/completed.json) · [成本](accounting.json)。项目OOD接近clean目标尚未实现。
