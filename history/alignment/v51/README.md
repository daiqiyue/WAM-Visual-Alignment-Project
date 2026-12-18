# 独立clean-only DINOv3密集patch教师替换

已完成v50正确性与512读出检查：[完整实测](../v50/smallfit512_findings.md)。本分支保留warm-native动作DiT/LoRA、八深度残差读取、H17、视频LoRA、0.1cosine、动作/视频FM与学习率；只将普通Theia教师及必要预处理换成既有DINOv3-B16。教师与loss-only projector不进入部署。

所有主训练独立从C0开始，发布C0见过libero_all，后训练仅cleanLIBERO10。308训练episodes、71独立验证episodes/142固定窗口；20k锁定终点，5k分段恢复核验。没有Plus图像或扰动算子加入训练。标签仅loss，64项RAM缓存，不建DINO磁盘特征。

新旧对照用相同140已暴露Long视觉开发案例：20clean，光照/背景纹理/传感器各40；复用无对齐与普通Theia的280有效旧结果。一个seed开发子集，不是完整Plus或未见final；不会按成功率挑选checkpoint或重跑真实失败。

新代码完整绑定198来源。CPU预检与真实无教师policy/IPC/reset检查通过后才自动准入20k训练；提交不代表开始或完成。当前主要作业和状态见[RUN_PLAN.yaml](RUN_PLAN.yaml)、[预备作业](preparation_jobs.json)、[训练作业](main_jobs.json)、[控制器](main_controller_status.json)。原v3-v50冻结源码、checkpoint和结果不覆盖。

新分支保守新增3GB预留，合并已有在途计划条件预测396.952GB/400GB；预测不是未来峰值实测，保存前仍核实全共享目录实际占用。不删除旧checkpoint、不重复下载权重、不公开上传。

[固定训练/案例协议](main_execution_plan.json) · [评测执行绑定](evaluation_execution_plan.json) · [小样本准入证据](../v50/decision_after512.json)
