当前缓存已全部完成：71episode/142窗口、1001GPU秒，模型验证尚未运行。入口：[cache_completed_findings.md](cache_completed_findings.md)。下方为历史阶段记录。

后续实际进度：缓存GPU smoke161秒与CPU9秒已通过，1张图已实际AI查看，四组缺失缓存继续。最新入口：[render_smoke_findings.md](render_smoke_findings.md)。下方CPU检查为保留的阶段记录。

# 全部71个保留episode：独立验证覆盖补充

CPU实际检查已经完成（qualification.json）：71个episode/142个原定义的25%与75%窗口，原始状态、XML、动作与哈希可读；原20窗口的归一化动作/掩码逐项精确相同，训练episode重叠0。标签数组写团队assets，不复制旧模型。

当前原生RGB只缓存10个验证episode/20窗口。另61个episode/122窗口尚未重渲染，新的current proprio也未产生；绝不把旧LeRobot图像或proprio当原生输入。扩展模型验证not run，无新GPU/训练/rollout。

validation_protocol.json已经在新完整训练/闭环成绩之前锁定：全71episode全部使用，只比较同一两个固定5000终点；当前新终点尚不存在，必须等6911230真实终审后绑定哈希，不挑中间checkpoint。先要求原20输入与已有逐项指标复现，再允许新的142窗口统计；新统计单独列，不混到20窗口曲线或闭环成功率。

下一步：复用原v14已审计的同状态原生渲染函数，准备独立缓存计划，先一个缺失episode的GPU smoke，再生成其余缺失数据并CPU终审。当前还没有提交这些GPU任务；正式/140预留不运行，现有5000训练及40案例闭环协议不变。

原split任务索引属于数据集，不与benchmark policy ID混称；窗口的两次观察也不作为两条独立episode。该补充只提高独立离线验证覆盖，不能替代闭环收益证据。
