# LIBERO-Plus 玻璃模糊的等价加速

原生 5k 对照的 120 个已完成 Plus 开发案例里，两条 `noise_48` 占 968.12 秒，两条 `noise_41` 占 683.30 秒，合计占案例墙钟时间的 33.88%。耗时主要来自玻璃模糊逐像素生成随机偏移。加速批量获取相同偏移，用编译后的循环重现原 NumPy 两个像素视图顺序赋值的语义，保留 Gaussian、原输入和完整 MT19937 状态。[已完成案例的耗时拆分](runtime_breakdown.json)

| 核验 | 状态 | 实际证据 |
|---|---|---|
| CPU 7190693.4，固定真实摄像头图和合成矩形 | completed | 50 次 RGB 字节和随机数状态完全一致，等级 8 的真实图像算子中位 1.451→0.01154 秒 |
| H100 7190927，历时 483 秒 | completed | `noise_48` 历史 520 步轨迹，531 次实际渲染帧 RGB 字节及每次扰动后的完整 RNG 完全等价；同一输入帧算子中位 0.8567→0.01007 秒 |
| H100 7191069，历时 41 秒 | completed | 等级 8 加速接入原生 IPC，初始观测、520 条历史动作和终止结果精确相同 |
| H100 7191153，历时 356 秒 | completed | `noise_41` 的历史 236 步成功轨迹经原生 IPC 回放，247 次 RGB 字节和 RNG 状态完全一致，算子中位 1.329→0.00763 秒 |

IPC 回放 31.81 秒使用存档动作，原闭环 488.98 秒含实际模型推理。两个整段数字的计算内容不同。同帧影子比较给出的约 85 倍仅适用于等级 8 单次图像扰动算子。原始 benchmark、模型推理、当前计分作业、固定 manifest 以及已保存结果保持原样。新独立渲染入口默认只批准 `noise_48`，仅在显式加载核验合同后启用。

等级 1 补充检查用原生 5k 的历史成功案例 `plus_t07_c2_v0_i07`，重放固定的 236 条已执行动作并复现成功终止。等级 8 的回放复现了原试验的超时。以上诊断均不新增策略分数。

[CPU 核验](CPU_7190693_4/completed.json) · [逐帧 H100 核验](GPU_7190927/completed.json) · [原生 IPC 核验](TRANSPORT_7191069/completed.json) · [等级 8 启用合同](qualified_renderer.json) · [等级 1 实际 IPC 核验](SEVERITY1_7191153/completed.json) · [现有候选的独立计分进度](verified_plus_progress_20261120.json)

H100 7191534 completed the joint opt-in renderer's fast IPC test in 51 allocated seconds. Both archived cases replayed in the same native renderer process, with 520-step timeout and 236-step success respectively. Current scored evaluations retain their original renderer. The next newly locked evaluation can pin this qualified engine and must retain the canonical raw-start and action-transport checks. [Two-case IPC validation](PRODUCTION_RENDERER_7191534/completed.json) · [Opt-in contract](production_renderer_contract.json)
