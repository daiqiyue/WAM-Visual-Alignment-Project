# 未来噪声共识推理

使用原生 5k 动作策略。每次重规划对同一当前观察做三个前向，各用独立且固定偏移的未来视频噪声，三次均保留原动作扩散种子。将三个完整 8 步动作块换回训练归一化坐标，选取与另外两个总 L1 距离最小的实际动作块。平移、旋转和夹爪一起从同一次采样保留。无权重更新，无未来图像和在线教师。

H100 7190617 完成 142 个 clean 验证窗口、71 个隔离示范。两条已保存 clean 开局的原始方案逐字节复现，模型张量和抽样外部 RNG 均保持。92/142 个窗口选出了与单次抽样不同的动作块，夹爪序列改变 0/142。原始与共识的连续动作误差及在同一 H100 上的单次规划时间如下。

| 指标 | 原始单次抽样 | 三次抽样选取动作块 |
|---|---:|---:|
| 全 8 步动作 MAE | 0.011981 | 0.011808 |
| 前 4 步动作 MAE | 0.011867 | 0.011712 |
| 推理耗时中位数 | 0.254 秒 | 0.758 秒 |

已通过事先固定的 clean 验证门槛。动作误差改善约 1.4%，目前没有该方法的闭环成绩。固定闭环复用同 20 clean 和 120 个已曝光 Plus 开发案例。租约和每案例数据预算不会覆盖旧结果。CPU 7190693 上的独立子任务正在核对全量磁盘预留和调度，新的输出预算为 475 MB。已有原生 140 条参考记录实占约 368 MB。所有调度在 PACE 限制内执行。 [完整 clean 验证](GPU_7190617/completed.json) · [评测调度](development/dispatch.json)

独立 CPU 阶段复扫实测与预留合计 399,932,854,758 B，低于 400 GB。固定 clean 首片已提交 H100 7190849，等待 PACE 资源，50 分钟以上的回填空档可启动，最长时限仍为三小时。实际评分后逐块核对三个视频种子、共同动作种子和执行动作哈希。 [共享盘配额](development/capacity.json) · [锁定评测](development/plan.json)

## 2026-11-20 闭环与 Plus 启动修复

H100 7190849 完成全部固定 clean，独立配对为共识 20/20、原生 20/20。651 次共识规划的延迟中位 0.763 秒、经验 P95 0.771 秒，包含三次视频噪声前向和动作采样。[独立验收](development/verified_shard0.json)

首个 Plus 作业 7191082 因未继承本地 MagickWand 环境，在首条试验的第一次动作前退出。保留日志和两份原始失败文件。CPU 通过原 vendor 运动模糊算子实际验证本地配置，归档零动作租约后，用完全相同的模型、案例、随机种子和评测脚本启动 7191268。已锁定的 120 个案例、评测哈希及得到的 clean 结果保持。以独立完成分片为 Plus 成绩来源。[恢复凭证](development/magick_environment_recovery.json) · [当前 Slurm 作业](development/dispatch.json)

## Actual seed scope

The v126 same-observation preflight showed that the released `Cosmos25.prepare_latents` uses the supplied generator both for the VAE posterior and for the future noise tensor. Varying the inherited `prepare_current` seed in v124 therefore changes both sampled current-video conditioning and future slots. Current RGB, instruction, proprio and the action-diffusion seed are shared across all three draws. Historical v124 statistics remain genuine for this joint video-conditioning ensemble. A causal claim about isolated future noise requires fixing the observed latent before changing the unobserved slots, as v126 does. [v126 mechanism and preflight](../v126_future_noise_consistency/README.md)

H100 7191268 completed the first 20 actual Plus cases. Independent CPU verification found 18/20 for both the ensemble and native 5k, with identical success/failure outcomes for every case. The next fixed shard runs as 7191583. [First Plus shard](development/verified_shard1.json)

## 完整开发成绩

H100 7193373 和复核 7193220 均正常完成。全部 20 个 clean 和 120 个已暴露 Plus 开发案例均已验收。同一 5k 权重下，联合共识和单次抽样的 clean 均为 20/20，Plus 为 69/120 和 65/120。10 个改善、6 个退化，按任务重采样的描述区间为 −4.17 至 +10.83 个百分点。分项依次为光照 36/40 对 32/40、背景 11/40 对 12/40、传感器 22/40 对 21/40。Plus 实际规划中位耗时为 0.760 秒和 0.256 秒。没有在七类最终留出上测试。[完整配对结果](development/summary.json)
