# 32-token接口只读排错入口

本目录读取v67三组与v34旧warm baseline的锁定20k模型，不训练、不新增完整闭环。

[最终报告](findings.md) · [真实状态](STATUS.md) · [预锁诊断](diagnostic_plan.json) · [补充memory协议](memory_probe_plan.json) · [CPU checkpoint检查](weights_cpu_completed.json) · [主GPU原始输出](GPU_completed.json) · [memory对照原始输出](native_memory_completed.json) · [固定旧录像审阅](video_review_notes.md)。

原始失败GPU_failed.json和probe.py保留；helper_regression_revision1.json复现并验证独立probe_revision1.py。原v67训练/推理源码与结果未改。大资产在Shared v68_interface_audit；本目录只有代码和小型证据。
