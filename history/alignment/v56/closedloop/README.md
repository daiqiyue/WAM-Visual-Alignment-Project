# 完整20k后的固定开发评测

[冻结264来源/案例契约](execution_plan.json) · [执行跟进器](controller_jobs.json) · [实时状态](../evaluation_controller_status.json)。

两个模型各140案例，最大280新rollout，复用旧baseline/普通Theia的280条。旧案例/随机数规则在主训练前固定，只用于已暴露开发；不是v3 final、完整Plus或未见最终测试。每组7个20案例shards；实际20k+独立CPU之前不提交GPU评测。

恢复全部340学习张量，严格检查C0/源码身份，仅将已审计inference_teacher_present False→None元数据用于和训练严格比较；随后移除loss-only projector，teacher必须None，检查无训练attention capture。每个GPU评测先做真实native/Policy/IPC动作等价，再运行第一个环境trial。首20完成后，只按基础设施资格提交其余120，成功率不参与准入。每trial重置counter/缓存/RNG，记录全部动作seed和原始物理/RGB起点，与旧对照及另一个模型配对；动作执行后轨迹自然分歧。

有效step-limit失败不重跑。基础设施错误单独记录，旧metadata/视频保留，执行器不自动GPU重试。训练完成不等于评测完成，排队不计结果。全部14shards真完成后生成560条总表及全部净获益/损失；不按成绩调参或选择checkpoint。

CPU入口预检另在preflight_completed.json记录，不冒充实际GPU部署或rollout完成。每次写入查整个Shared400GB上限，资产纳入主试验3GB预留。
