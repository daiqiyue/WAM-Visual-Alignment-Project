# v16：两组5000训练已完成并通过审核，闭环评测进行中

两组均为seed0、各自独立从发布C0初始化，保留原native action expert、video/action rank8 LoRA、八组多层残差读取模块。C0见过libero_all；本轮后训练只使用LIBERO-10。两组唯一匹配因素为实际actor memory一致性权重0与0.1，图像缓存、采样序列、LR1e-5、batch1和5000更新相同。

| 指标（越低越好） | 增强基线 | 增强＋memory alignment | 相对基线变化 | 更低的任务数 |
|---|---:|---:|---:|---:|
| Clean动作FM | 0.02453925 | 0.02452222 | -0.07% | 6/10 |
| 官方光学动作FM | 0.04523906 | 0.04359698 | -3.63% | 7/10 |
| 光度动作FM | 0.05502651 | 0.05397689 | -1.91% | 7/10 |
| 背景动作FM | 0.27236490 | 0.26009913 | -4.50% | 6/10 |
| 官方光学memory误差 | 0.07734117 | 0.05714532 | -26.11% | 10/10 |
| 光度memory误差 | 0.08447499 | 0.06442073 | -23.74% | 10/10 |
| 背景memory误差 | 0.25888407 | 0.19421930 | -24.98% | 10/10 |
| Clean视频FM | 0.12206708 | 0.12197309 | -0.08% | 7/10 |

离线终点：memory误差约低26.11%，光学/背景动作FM低3.63%/4.50%；clean和videoFM几乎相同。主效果仍是有限的离线差异，不能把loss下降、memory更接近或动作改变等同于OOD成功率提升。双方相对C0都有较大验证改进；不能把共同的数据增强/继续训练效果全部归给alignment。

七个固定原始验证点0/500/1000/2000/2500/3500/5000均保留，验证只用20窗口/10episode，原71验证episode没有加入训练。3500到5000仍有部分验证进展，不能仅凭终点或小幅改善宣布充分收敛；本轮5000预算已经结束，不自动加到10k/20k，也不从中间checkpoint挑控制成绩。

两个GPU作业6893179/6893181均COMPLETED，各7661分配GPU秒。CPU6893180/82各99秒审核通过：336张量及optimizer有限、完整5000访问序列/coverage、全部验证点、下一步参数与全部loss精确恢复、原生四步8x7动作采样重复检查通过。

CPU6895200完成10秒，确认锁定5000与恢复测试latest的parameters、optimizer、RNG、initialization、sources、step、coverage全部精确相同，原500/1000/2000/2500/3500 checkpoint哈希不变。没有只检查未用于评测的权重。终点曲线CPU6893227完成19秒，所有图表为AI检查，未编造人类审阅。

CPU6895300完成7秒：每组实际5000动作更新、4878次有效clean videoFM（122次因原有future有效性条件跳过），1987真实窗口、308训练episode。示范长度四区间1246/1313/1276/1165；原光度增强2509、官方外部光学2491，全部50个组合已消费，两组metadata逐访问一致。后3000访问是对既有窗口的重采样，不是新物理示范。

本轮两次完整训练共15322分配GPU秒（4.2561 GPU小时），加两组16步smoke所在单GPU作业633秒为15955秒（4.4319 GPU小时）。包括初始化/验证/保存/恢复的分配时间，不是纯kernel时间；未计仍运行的闭环评测、CPU分析或整个旧项目费用。用户总GPU小时上限已移除，实际Slurm限制仍适用。

## 正在执行的闭环评测

固定5000权重在新控制结果之前绑定；两组各40旧开发案例（10clean＋30OOD），GPU6895899/6895900实际RUNNING，CPU6895901在两者结束后做80条完整审核。不是v3 final补跑或完整LIBERO-Plus；保留140组合仍未提交。

各trial重置counter/cache/RNG，保留原8步重规划/520步上限、动作归一化和native四步sampler。相同case起点与随机规则配对，动作执行后状态自然分歧。真实520步失败不为提高成绩重跑，基础设施错误与策略失败区分。

当前评测进度仅按实际status记录，完整clean/OOD成功率尚不可用：
{
  "native_official_aug": {
    "GPU_job": "6895899",
    "status": "running",
    "completed_trials": 12,
    "planned_trials": 40,
    "error": null
  },
  "native_official_memory": {
    "GPU_job": "6895900",
    "status": "running",
    "completed_trials": 12,
    "planned_trials": 40,
    "error": null
  }
}

训练使用已知官方光学算子/强度；这组开发的sensor案例不是未见家族泛化。训练／验证episode独立也不证明旧开发初态没出现在示范或C0。旧2000步模型只是历史参考；新主对照是同5000预算的两组。

动作曲线：/path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_05000/validation_action_loss.png
对齐/视频曲线：/path/to/shared/assets/cosmos_visual_alignment/figures/v16_official_memory/actual_05000/validation_alignment_loss.png

下一步决定：先完成固定80条配对闭环和逐案例收益/损失审核，再判断是否有值得后续验证的控制信号。当前尚未证明OOD显著改善或接近clean，目标未达到。
