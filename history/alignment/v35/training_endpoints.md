# 七个 20,000 步训练端点

核验记录时间为 2026-11-13T19:06:10.713296+00:00。

七个模型均已完成 20,000 次优化器更新，实际覆盖相同的 308 个 clean LIBERO-10 训练 episodes、17,788 个不同窗口。验证为独立的 71 个 episodes、142 个固定窗口。共同 C0 与原动作初始化哈希一致，保存恢复及原生动作采样检查通过。

| 方法 | 动作验证 loss | Theia cosine loss | 各自额外辅助 loss |
|---|---|---|---|
| baseline | 0.004293 | unavailable | unavailable |
| patch | 0.004310 | 0.279202 | unavailable |
| relation | 0.006177 | 0.278342 | 0.026542 |
| cross_view | 0.007491 | 0.276112 | 0.354076 |
| temporal_stage | 0.004658 | 0.545974 | 1.758804 |
| weighted | 0.004320 | 0.284461 | unavailable |
| projected | 0.007174 | 0.276625 | 0.356782 |

额外辅助目标采用各自的量纲。发布 C0 见过 libero_all，本轮后训练只使用 clean LIBERO-10。新候选独立从 C0 开始。

评测曾因 IPC 自检在任务目录设置前触发配对守卫而退出。七个旧分片的有效 rollout 数为零，原失败日志和目录均已保留。独立适配层通过 CPU 回归、真实 GPU IPC 等价检查和首条有效配对 rollout 后，批量评测已恢复。

新控制成功率仍在生成。全部案例为已暴露的 LIBERO-Plus 视觉扰动开发子集，一个训练 seed。学习曲线见 learning_progress.md，checkpoint 实际共享路径、哈希和训练作业编号见 training_endpoints.csv。
