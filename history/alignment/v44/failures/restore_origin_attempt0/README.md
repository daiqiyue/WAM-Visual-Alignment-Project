# 终点恢复被误判为外部起点

7087424 与 7087425 各完成 16 次更新并写入 latest checkpoint；接下来 core.run 以相同下一次更新验证恢复。原 v44.train.load 用“resume_origin.json 不存在”判断外部恢复，而从 C0 开始的运行本来没有该文件，因此错误要求 latest.step == start(0)，实际是 16。两者 FAILED 1:0，分配 400/644 GPU 秒，不计成功资格。

影响范围：新 v44 所有 cold-start 终点恢复；不涉及旧 v3/v4/v34/v37/v38/v39/v42 训练，也没有更改参数更新计算。失败 checkpoint 与全部更新、验证和源码保留在 outputs/*attempt0，原 jobs/controller/日志在此归档。

独立 train_restore_v2 + restore_contract_v2 修复按实际路径识别 external_resume 与 internal_endpoint_test，并分别检查起点/终点步数和 optimizer；采用 attempt1。CPU 回归覆盖 6 组起终点、重复内部恢复及 18 个错误输入。必须另做真实 GPU 全状态、下一更新和原生采样检查；CPU 通过不代表已完成 GPU 恢复。没有把基础设施修复作为方法贡献。
