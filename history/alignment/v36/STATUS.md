# v36 实际完成状态

两支5000步训练与四模型160条闭环评测全部completed；16个GPU作业COMPLETED 0:0。直接在线/蒸馏配对CPU分析也已完成，无新增rollout。

Clean均10/10；OOD无对齐14/30、普通Theia17/30、在线Theia17/30、蒸馏15/30。在线相对普通Theia1获益1退化、净零；蒸馏相对普通Theia3获益5退化、净−2/30。未证实额外控制收益，两支不自动延长到20k。

[完整解释和成本](closedloop_review.md) · [逐案例](results/rollouts.csv) · [成功率图](results/success_rates.png) · [直接特征来源配对](semantic_source_comparison.md) · [全部160个视频](video_index.csv)

独立的v37随机动作头无对齐基线正在恢复续训，属于另一个训练充分性问题，不是v36的20k扩展。[v37](../v37/README.md)。本轮旧状态全文保存在v37/documentation_history/before_v36_completed_review_20261115。
