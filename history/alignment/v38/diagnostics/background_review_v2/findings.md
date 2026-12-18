# 新20k模型：全部10个背景案例的固定录像审阅

已实际AI查看10张对照图、两模型各5个固定帧（0/64/128/256/512），每帧显示外部和腕部两相机，共100个相机对采样位置。不是连续完整录像审阅，也不是人类审阅。全部10个背景任务均纳入，没有按结果挑片。

两模型都0/10，全部是真实520步失败，未见基础设施错误。原起点状态精确配对；执行后轨迹自然分歧。控制组是同结构随机动作头，不是更强的原C0/native warm参考。

| eval任务编号 | 稀疏图中可见现象 |
|---|---|
|0|Both approach the food containers without completing both basket placements in the sampled frames; trajectories and contacted containers differ.|
|1|Both move among front food packages; neither sampled sequence shows the required cream-cheese-and-butter basket completion. Do not infer object identity or exact grasp events from sparse wrist images.|
|2|Both sweep around the stove region; sampled moka pot remains off the target stove. Knob-state success is not adjudicated from these thumbnails.|
|3|Control approaches the bowl/drawer region; drawer remains open at the last sampled frame. Theia also remains around the exterior bowl/cabinet area. Full goal fails for both.|
|4|Both disturb/approach the front yellow mug; neither sampled sequence completes both prescribed mug-to-plate placements.|
|5|Both approach the book/caddy area and later move away; no completed book placement in the sampled frames.|
|6|Control repeatedly approaches the white mug. Theia tips the mug and moves toward the pudding package; the required combined placement is not completed.|
|7|Control appears to place one can in the basket around sampled step128, but the two-object goal still fails. Theia follows a different manipulation sequence without full completion. Partial progress is not task success.|
|8|Both approach the stove/pots region without completing the two-pot transfer in the sampled frames.|
|9|Both approach the yellow mug near the open microwave; late frames show a tipped/displaced mug and no completed mug-inside/door-closed goal.|

没有观察到Theia改善这10个背景任务的完成率；部分轨迹能接近或移动目标，不等于完成。不能从五个时间点证明共同视觉故障、准确接触时刻或具体因果机制。clean也只有4/10和5/10，随机动作头学习不足与OOD不变性不能由本诊断分离。

原固定50k训练充分性实验已在这些结果审阅前准入，继续原配置。这里不新增训练、不调gate/层/权重，不重新评测旧案例。

首次CPU7095273因Plus缺少instruction字段而FAILED1:0/136秒，独立v2只改为实际base_task_name标签；CPU7095388 COMPLETED0:0/198秒。旧脚本/日志/空输出保留，没有重跑策略。

[20条案例与视频来源](results/cases.csv) · [逐任务AI观察和图像哈希](visual_review.json) · [测量数据](results/measurements.json)
