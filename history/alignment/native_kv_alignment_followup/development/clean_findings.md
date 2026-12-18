# 当前K/V对齐：已完成的clean开发评测

新候选固定15k checkpoint的20条clean rollout全部实际完成，GPU7266991 COMPLETED0:0，冻结评测控制器逐案例审核通过。成功20/20（100%）。所有十任务各两个初始化，不依赖成功筛选或重跑；状态/图像/proprio、RNG/counter/cache与实际动作数组均由原审核器检查。

| 参考 | Clean成功 |
|---|---:|
| 共同v18410k起点（复用旧有效结果） | 20/20 |
| 同预算无新增K/V损失15k（复用旧有效结果） | 20/20 |
| 当前K/V对齐15k（本轮新增） | 20/20 |

相对匹配对照新增成功0、失去成功0，净差0个百分点。它说明没有在这20个已暴露clean开发案例观察到成功率下降，不能证明普遍clean等价、OOD收益或统计显著性。不是重新评测发布C0，也不是新训练seed。发布C0曾见libero_all，本轮后训练仍仅clean LIBERO-10。

该分片分配GPU973秒，包含启动、校验、恢复、渲染和rollout，不是纯推理延迟。后续固定120个Plus视觉开发案例尚未完成；新OOD成功率为空，不按clean成功改策略、checkpoint或案例。

[实际clean完成凭据与来源SHA](clean_completed.json) · [审核后的逐案例](verified_shard0.json) · [全140原调度](dispatch.json)。
