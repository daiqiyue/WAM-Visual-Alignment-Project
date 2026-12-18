# v9 扰动覆盖配对实验：实际完成结果

两组各2000次动作更新，80条新增开发rollout；另复用80条v8同预算结果。
单训练seed、已暴露的开发案例，不是完整LIBERO-Plus或新的未见测试。

|增强配方|设置|Clean|OOD|光照|背景|传感器|
|---|---|---:|---:|---:|---:|---:|
|v8_original|augmentation_only|9/10|17/30|8/10|5/10|4/10|
|v8_original|memory_consistency|9/10|19/30|9/10|6/10|4/10|
|v9_coverage|augmentation_only|9/10|15/30|7/10|4/10|4/10|
|v9_coverage|memory_consistency|9/10|16/30|8/10|4/10|4/10|

## 传感器子类别：保留未覆盖项

|类别|旧增强对照|旧增强一致性|新增强对照|新增强一致性|
|---|---:|---:|---:|---:|
|motion_blur|unavailable (0 planned)|unavailable (0 planned)|unavailable (0 planned)|unavailable (0 planned)|
|gaussian_blur|0/1|0/1|0/1|0/1|
|zoom_blur|3/3|3/3|3/3|3/3|
|fog|1/5|1/5|1/5|1/5|
|glass_blur|0/1|0/1|0/1|0/1|

该开发清单每模型包含1个Gaussian、3个zoom、5个fog、1个glass案例；没有motion blur案例。
这些极小子组仅用于描述，不能当作各扰动类别稳定成功率或五类完整评测。
保留既定80条清单，不因训练增强包含motion blur而在查看成绩后追加或替换案例。

## 全部配对翻转：不只展示收益案例

- 同新增强 method vs control：clean_case006，clean，loss。
- 同新增强 method vs control：clean_case009，clean，gain。
- 同新增强 method vs control：plus_case007，plus，gain。
- 同新增强 method vs control：plus_case013，plus，loss。
- 同新增强 method vs control：plus_case015，plus，gain。

相对旧增强的全部翻转：

- augmentation_only：plus_case007，Background Textures，loss。
- augmentation_only：plus_case013，Background Textures，gain。
- augmentation_only：plus_case015，Light Conditions，loss。
- augmentation_only：plus_case025，Background Textures，loss。
- memory_consistency：clean_case006，Clean，loss。
- memory_consistency：clean_case009，Clean，gain。
- memory_consistency：plus_case010，Background Textures，loss。
- memory_consistency：plus_case013，Background Textures，loss。
- memory_consistency：plus_case018，Light Conditions，loss。

## 解释边界

40/40组间及80/80跨配方的初始物理状态/输入通过核对；每次trial重置counter、缓存和RNG。执行后状态可自然分歧。
同v9增强内比较额外memory一致性loss；v8→v9同时改变增强分布，不能把其收益全归因于alignment。
官方Plus传感器类别启发了增强覆盖，但实际训练使用自定义近似，不是官方算子逐位复现。
memory目标是自身stop-gradient clean student，不是新增冻结语义教师。没有在线教师。
教师/辅助loss下降不是成功率证据；单seed小子集的净成功数不等于普遍显著性。没有伪造人类审阅或语义失败标注。
实际策略失败终止类型：{'520_step_limit': 31}。不为改善成绩重跑真实step-limit失败。

## 成本与入口

v9实际分配GPU秒：11589；旧v8费用另计25505秒。CPU分析不算GPU。
全部视频：evaluation/control_gallery.html；逐例CSV：evaluation/closedloop_by_case.csv。
同预算新旧配方逐例比较：evaluation/recipe_comparison_pairs.csv。
图：figures/success_rate_matched2000.png、figures/success_rate_recipe_comparison2000.png。
训练/验证：learning_progress.md；当前checkpoint、协议、源码哈希均在各evidence入口保留。

自动汇总结果已由assistant核对原始记录、Slurm终态和图表；human reviews仍为0，没有人类失败语义标注。


## 最终核对与下一步决定

训练6863653 COMPLETED7363GPU秒；评测6865025 COMPLETED3527GPU秒；最终CPU6865026 COMPLETED19秒/0:0。全部80条有效，40对组内及80对跨配方起点/输入匹配；counter/cache/RNG/动作与源码契约检查通过。31次失败均为真实520步上限，没有基础设施错误或为改善成绩重跑。

额外一致性loss的OOD配对为2收益（plus_case007、015）、1退化（013），净+1/30；clean则1收益009、1退化006，净0。背景和传感器总成功数均无改善。方法OOD53.3%仍比自身clean90%低36.7个百分点，不能称为接近clean，更不能据此宣称普遍显著收益。

两组新配方均低于旧v8同预算结果：对照17→15，方法19→16。Memory验证差异虽减少12.74%，clean动作FM更高4.50%，增强动作FM仅低1.08%；本轮支持“训练分布上的特征一致性学到了，但控制转化有限”。不按当前配方继续加步数，不启动新正式三seed或预留140案例。旧v3/v4/v5和v8结果/协议保持原样。

本轮实际699+7363+3527=11589GPU秒，即3.2192 H100 GPU-hours，低于18000秒上限。它包含分配期间的加载和CPU仿真等待，不是纯模型计算时间。旧v8两阶段25505秒另计；仅v8+v9两轮合计37094秒/10.3039GPUh，不是整个项目总费用。

在线两模型架构相同、无额外视觉教师。驻留policy每8动作chunk中位数：对照0.258251秒（1766chunks）、方法0.256486秒（1728chunks）；范围排除renderer/IPC/模型加载，包含首prompt编码。不要把这点顺序计时差异归因于训练loss的在线开销。两模型parent Torch峰值均22000140800bytes（约20.49GiB），并非含renderer的整卡NVML峰值。

所有5个组内翻转案例、两个方向的视频均列于paired_flip_videos.md；没有只展示收益或失败。完整80视频仍在evaluation/control_gallery.html。清晰版跨配方图：figures/success_rate_recipe_comparison2000_readable.png；原始图及其哈希保留。

下一项只测试Theia监督源H8→H17：H17是原生动作memory的直接基础，H8也已有残差/上游读取路径；这是新层选择消融，不是已确认H8失效或旧实现断开的因果结论。保留v7同一Theia、数据/目标/冻结范围/优化器和动作结构，从原始C0独立开始，匹配参考为v7无对齐及Theia-H8。它使用v7未增强配方，不能把v9增强对照冒充匹配基线。实现与CPU检查位于../v10；GPU烟测、完整训练和新rollout均未运行，必须先通过H8重放、H17原生一致性/梯度/恢复与实测成本门控。
