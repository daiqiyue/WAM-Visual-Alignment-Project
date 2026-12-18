# v8 续训与闭环评测完成：未获得可信的额外 OOD 收益

状态：completed。本次两组各自从原始2000 checkpoint恢复至总4000步，未继承2016 smoke权重。训练6859750完成；固定80条新开发rollout6862106完成；CPU完整配对/跨阶段汇总6862107完成，CPU图6862398完成。旧v3/v4/v5、v8原2000步checkpoint/结果/协议保留，不补跑v3final。

## 原始成功数

|更新数|设置|Clean|光照|背景纹理|传感器扰动|OOD合计|
|---:|---|---:|---:|---:|---:|---:|
|2000|augmentation_only|9/10|8/10|5/10|4/10|17/30|
|2000|memory_consistency|9/10|9/10|6/10|4/10|19/30|
|4000|augmentation_only|10/10|7/10|4/10|4/10|15/30|
|4000|memory_consistency|10/10|8/10|5/10|3/10|16/30|

每个模型10个clean、30个OOD，单训练seed，已暴露开发集；不是完整LIBERO-Plus或新正式未见测试。该轮80条都是新增；跨阶段比较另复用80条旧结果，不把160行比较表说成160条新评测。140条预留测试案例未运行。

## 配对与控制结论

4000步方法相对同增强对照仅2收益1退化，净增1/30（+3.33个百分点）；clean均10/10。收益都集中于benchmark task3，不能说跨任务普遍改善：

- loss: plus_case005，benchmark task1，Sensor Noise；`LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket_view_0_0_100_0_0_initstate_0_noise_30`。
- gain: plus_case009，benchmark task3，Light Conditions；`KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_light_49`。
- gain: plus_case010，benchmark task3，Background Textures；`KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_table_22`。

从2000→4000，**两组都没有任何新增OOD成功案例**。对照丢失plus_case009/025；一致性方法丢失plus_case005/013/018，OOD19/30→16/30（-10个百分点）。两组都恢复clean_case009（微波炉），但更多训练并未改善OOD，不能把clean恢复或训练loss下降当成鲁棒收益。旧2000步的有限正向信号没有在延长训练后扩大。

独立CPU检查：4000两模型40/40初始物理状态与输入匹配；跨2000/4000共80/80配对匹配。全部trial的counter/cache/RNG、chunk种子与实际动作记录检查通过。只能说起点/随机数规则配对，执行后轨迹可自然分歧。

所有记录到的策略失败终止类型：{'520_step_limit': 29}。没有基础设施错误，没有为改善成绩重跑520步失败。没有人类失败语义标注，不臆测抓取/接触的具体原因。完整视频入口为control_gallery.html，全部逐案例结果见closedloop_by_case.csv与closedloop_paired_cases.csv。

## Loss学会了什么

4000步验证20个固定窗口/10个episode-disjoint验证episodes，原始7阶段/模型全部保留并逐窗口匹配。对照/一致性：clean动作FM0.00303322/0.00303522（+0.066%），训练风格增强动作FM0.02378035/0.02302176（-3.19%），memory相对MSE0.10376687/0.08712496（-16.04%，10/10任务更低）。这是同状态干净/增强memory的学习进展；各模型目标是自身stop-gradient clean student，不是公共冻结语义教师。不能据此断言语义质量、收敛或控制泛化。

这里的augmented validation只使用训练风格的RGB增强，不是官方LIBERO-Plus闭环成功率或独立官方扰动验证。两组的该loss继续改善，但实际OOD均退化，直接说明它不能替代控制评测。也不能因此声称所有representation或未来tokens无用。

新训练覆盖每组308合格训练episodes、3926不同窗口；不是60固定窗口。C0发布时见过libero_all，我们的后训练只用LIBERO-10。原native future tokens、FP32时间/位置/动作归一化与采样协议均未改动。

## 资源与成本

本次增量实际GPU时间：smoke604秒（保留其SlurmTIMEOUT与已验证组件事实）+训练9832秒+评测3533秒=13969秒，3.8803 H100 GPU-hours，低于锁定17704秒上限。原2000阶段11536秒另计；v8两阶段累计7.0847 GPU-hours，不重置费用，不将CPU作业算为GPU。

- augmentation_only: resident policy chunk中位数0.265174秒（1723 chunks；排除renderer/IPC/模型加载，包含首个prompt编码），parent PyTorch peak allocated22000140800 bytes。
- memory_consistency: resident policy chunk中位数0.433814秒（1704 chunks；排除renderer/IPC/模型加载，包含首个prompt编码），parent PyTorch peak allocated22000140800 bytes。

两者在线架构与教师成本相同（无在线视觉教师），顺序计时差异仍未解释，不能把较慢的第二组归因于auxiliary loss的推理开销。峰值仅parent Torch分配，不等于含renderer的全设备NVML峰值。

- new_continuation_checkpoints: 984279040 allocated bytes；共享路径`/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v8/outputs/continuation4000_attempt0`。
- new_closedloop_assets: 205401600 allocated bytes；共享路径`/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v8/continuation/outputs/control4000_attempt0`。
- continuation_figures: 8230400 allocated bytes；共享路径`/path/to/shared/assets/cosmos_visual_alignment/generated_data/alignment/v8/continuation/figures`。

代码/日志留personal，checkpoint、视频、图在已授权team共享目录，未公开上传。所有锁定4000权重和42个策略/评测源码的哈希位于evidence/control4000_plan.json；实际Slurm计时在evidence/completed_job_accounting.json。

## 下一步决定

**不继续同配方加步数，不扩展Theia/S-VAM，也不启动新三seed/预留测试。** 当前没有接近clean的可信OOD结果。

只推进一个新的受控假设：训练增强覆盖与相机作用范围。已保存的pinned官方源码审计显示，LIBERO-Plus Sensor Noise仅作用于外相机，包含motion/gaussian/zoom blur、fog、glass；当前v8使用两相机独立的gain/contrast/channel变化与加性Gaussian noise（不是Gaussian blur）。这是一项可核实的覆盖差异，不是已证明的失败原因，也不是之前Robust-WAM的动作噪声解释。

下一配对试验将仅改变训练RGB增强配方，保留Cosmos、动作专家/多层读出、初始化、教师定义、LR、loss权重和数据划分；提供完全相同新增强下的无一致性对照。先CPU生成固定train案例并检查图像/映射/RNG，再以小型GPU正确性/成本smoke决定是否进入全覆盖单seed训练。不能用旧增强基线冒充新配方的匹配对照；不针对case ID训练，不使用heldout RGB或标签。具体可执行状态另记alignment/v9，所有v8结果保持不变。

这是仍在推进的目标；本阶段证据支持“学到了训练增强下的memory一致性，但其额外控制转化有限且续训未带来OOD净改善”，不支持普遍鲁棒性收益或项目已完成。

图：figures/success_rate_stage_comparison.png、figures/success_rate_matched4000.png；完整loss：figures/validation_loss_matched4000.png、figures/training_loss_matched4000.png。
