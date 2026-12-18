# v32 loss 字段说明

v32唯一改变是辅助目标：扰动观察的原生四步采样动作，对齐已有归一化示范动作标签。标签只进loss；推理不读标签。原主动作FM、视频FM、视觉梯度路由和执行协议不变。公共验证复用了旧诊断字段，因此必须按下表解释，不能只看字段名。

| 来源／字段 | 实际含义 |
|---|---|
| 训练 `sampled_action_alignment_loss`、`alignment_loss` | 当前真正优化的示范动作终点MSE；前7维、原mask，记录值未乘λ。 |
| 训练 `action_loss` | 半clean＋半aug的原动作FM，不包含辅助MSE或视频FM。 |
| 验证 `mean_*_expert_sampled_action_loss` | 原20固定验证窗口上四种观察条件的示范动作终点MSE，真正对应新辅助目标。旧基线训练日志没有此指标，不能推算或补造。 |
| 验证 `mean_*_sampled_action_loss`（没有expert） | 保留的自身clean与扰动采样动作一致性诊断；clean身份比较机械为0。不是v32优化目标，也不是动作正确率。 |
| 验证 `mean_alignment_loss` | 保留的描述性optical Memory MSE，真实目标是自身clean表示；不是v32训练用的示范动作MSE。 |
| 验证 `teacher_target_scope`、`sampled_target_scope` | 描述上述保留的moving-clean诊断。新优化目标由 `expert_target_scope` 和 `common_alignment_loss_definition` 明确记录，不能由旧字段推断训练仍用自身clean目标。 |
| 验证 `mean_action_loss`、`mean_*_action_loss`（不含sampled） | 原动作FM验证损失，可与同一协议的增强、Memory和v30比较。它不是四步采样输出MSE，不可按数值与后者排名。 |
| 训练 `video_loss`／验证 `mean_video_loss` | 原视频FM监督；真实未来RGB只进这个训练损失。损失不是完整生成视频质量，也不是控制成功率。 |
| 训练 `expert_action_target_mean_square` | 标签本身的能量描述，不是拟合误差，不用来判断收敛。 |

λ沿用0.33791022673520676，LR仍1e-5。相同λ不保证不同目标的实际梯度强度完全相同；clip和AdamW之后的效果也不能只由loss标量推断。MSE下降、动作变化、表示一致都不能替代闭环成功率。最终只使用固定5000 checkpoint做预定开发比较，不按中期曲线改权重或选早期点。
