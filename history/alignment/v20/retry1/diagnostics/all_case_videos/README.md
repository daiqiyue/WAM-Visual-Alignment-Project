# v20：全部开发录像的固定抽帧对比

入口：`plan.json`、`CPU_preflight.json`、`conditional_job.json`。

在新控制成绩产生前锁定全部40案例，不按成功或动作变化挑例子。两模型共80条已有录像；每条读取step0/128/256/384及最后pre-action帧。终止后的帧留空，最后帧不称为终止状态。两相机保持外部左、腕部右。只有原评测CPU终审成功后才执行，不新增任何rollout或GPU计算。

已完成：CPU真实读取四类各第一个旧Memory录像，帧数与元数据一致、尺寸256×512。

当前：CPU6911789依赖评测调度6911255；完整抽帧not run。结果后续为`summary.json`、`frames.csv`和`figures.csv`，图片写团队assets。AI实际查看前保持pending，人类审阅为0。该分析不修改训练/评测源码和已冻结计划；不是额外性能分母或因果同状态干预。
