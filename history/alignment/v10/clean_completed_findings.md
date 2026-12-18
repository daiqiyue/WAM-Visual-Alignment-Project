# H17固定开发集：clean已完成，OOD仍运行

|2000-step设置|Clean|
|---|---:|
|无对齐，复用v7|100% (10/10)|
|Theia-H8，复用v7|90% (9/10)|
|Theia-H17，新v10|100% (10/10)|

CPU6867319 COMPLETED1秒/0:0，重读本轮已完成记录及旧对照。全部10条新clean的counter/cache/RNG/动作记录通过，20对clean起始模拟器数组和第一张外部/腕部/机器人状态/指令输入精确匹配。

与无对齐基线的10个clean成功标签全部相同；与旧H8相比仅clean_case009（benchmark task9，mug放入微波炉并关闭）由失败变成功。该案例基线原本也成功，因此这是恢复clean表现，不是新OOD收益，也不能断言收益来自未来监督。

该CPU快照共验证15条新结果、30对起点，其中OOD仅是按既定顺序先完成的5条、类别不平衡。完整30条OOD成绩尚未产生，不将此前缀率写成整体OOD成功率。实际全程评测6867130继续运行；不为改善成绩重跑任何真实520步失败。

逐条及动作差异：evaluation/audit_snapshots/clean_completed/closedloop_paired_cases.csv。全部实际视频：该目录control_gallery.html；包括所有参考与已完成案例，不按成功挑选。没有人类失败语义标注。单seed、每任务每类别一个已暴露开发案例，不是完整LIBERO-Plus；v3结果和预留病例不变。
